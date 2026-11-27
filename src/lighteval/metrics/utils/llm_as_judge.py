# MIT License

# Copyright (c) 2024 The HuggingFace Team

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.


import asyncio
import gc
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from typing import Callable, Literal, Optional

from huggingface_hub import AsyncInferenceClient, InferenceTimeoutError
from pydantic import BaseModel
from requests.exceptions import HTTPError
from tqdm import tqdm
from tqdm.asyncio import tqdm_asyncio

from lighteval.utils.imports import raise_if_package_not_available, vllm_get_tokenizer
from lighteval.utils.utils import DEFAULT_REASONING_TAG_PAIRS, as_list


logging.getLogger("openai").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.ERROR)
logger = logging.getLogger(__name__)


DEFAULT_FORMAT = {"type": "text"}


@dataclass
class LitellmBackendOptions:
    """Options for the LiteLLM judge backend with default values.

    Attributes:
        caching (bool): Whether to enable caching for the API responses. Defaults to True.
        concurrent_requests (int): The maximum number of concurrent requests to the API. Defaults to 10.
        increase_max_tokens_for_reasoning (bool): Whether to increase the max tokens for certain reasoning
            models. Defaults to True.
    """

    caching: bool = True
    concurrent_requests: int = 10

    # Increases max_tokens depending on the model used, see implementation below
    increase_max_tokens_for_reasoning: bool = True


@dataclass
class VllmBackendOptions:
    """Options for the vLLM judge backend. The defaults keep the historical behaviour.

    Attributes:
        temperature (float | None): Sampling temperature. None takes the judge model's
            ``generation_config``, and decodes greedily when it recommends none.
            Defaults to 0.8.
        top_p (float | None): Nucleus sampling. None takes the judge model's
            ``generation_config``. Defaults to 0.95.
        seed (int | None): Per-request sampling seed, so that a sampled judge gives the
            same verdicts across runs. Defaults to None (unseeded).
        dtype (str): Weights dtype of the judge engine. "auto" keeps the checkpoint's,
            which bf16 models need (they can overflow in float16). Defaults to "float16".
        chat_template_kwargs (dict | None): Extra variables for the judge's chat template,
            e.g. ``{"enable_thinking": False}``. Defaults to None.
        share_engine (bool): Keep the engine after a batch and share it with every judge
            asking for the same model and engine settings, instead of loading the model
            again for each judge and each task. A judge on another model releases it
            first. The pipeline releases shared engines after computing metrics,
            including on failure. Defaults to False (dropped after each batch).

    The engine itself is sized with the ``LIGHTEVAL_JUDGE_MAX_MODEL_LEN``,
    ``LIGHTEVAL_JUDGE_GPU_MEM_UTIL`` and ``LIGHTEVAL_JUDGE_ENFORCE_EAGER`` environment
    variables, and ``LIGHTEVAL_JUDGE_VLLM_KWARGS`` (a JSON object) adds any other
    ``vllm.LLM`` argument, e.g. ``{"quantization": "fp8"}``.
    """

    temperature: float | None = 0.8
    top_p: float | None = 0.95
    seed: int | None = None
    dtype: str = "float16"
    chat_template_kwargs: dict | None = None
    share_engine: bool = False


# Engines kept by judges with ``share_engine``, keyed by their vllm.LLM arguments.
_SHARED_VLLM_ENGINES: dict[str, tuple] = {}


def _vllm_engine_kwargs(model: str, options: VllmBackendOptions) -> dict:
    kwargs = {
        "model": model,
        "max_model_len": int(os.environ.get("LIGHTEVAL_JUDGE_MAX_MODEL_LEN", 65536)),
        "gpu_memory_utilization": float(os.environ.get("LIGHTEVAL_JUDGE_GPU_MEM_UTIL", 0.8)),
        # LIGHTEVAL_JUDGE_ENFORCE_EAGER=1 disables CUDA graphs for the judge engine.
        # Needed on some GPUs (e.g. NVIDIA GB10 / vLLM 0.27), where the judge's cudagraph
        # replay hangs on the last batch. Off by default (unchanged elsewhere).
        "enforce_eager": os.environ.get("LIGHTEVAL_JUDGE_ENFORCE_EAGER", "").lower() in ("1", "true", "yes"),
        "dtype": options.dtype,
    }
    kwargs.update(_vllm_extra_kwargs())
    return kwargs


def _vllm_extra_kwargs() -> dict:
    raw = os.environ.get("LIGHTEVAL_JUDGE_VLLM_KWARGS") or "{}"
    try:
        extra = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"LIGHTEVAL_JUDGE_VLLM_KWARGS is not valid JSON ({e}): {raw!r}") from None
    if not isinstance(extra, dict):
        raise ValueError(f"LIGHTEVAL_JUDGE_VLLM_KWARGS must be a JSON object, got {raw!r}")
    return extra


def _shutdown_vllm_engine(engine) -> None:
    """Release an engine's GPU memory: with the V1 engine, dropping the last
    reference is not enough until the engine core is shut down.
    """
    engine_core = getattr(getattr(engine, "llm_engine", None), "engine_core", None)
    if engine_core is not None and hasattr(engine_core, "shutdown"):
        try:
            engine_core.shutdown()
        except Exception as e:
            logger.warning(f"Could not shut down the vLLM judge engine: {e}")
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass


def cleanup_shared_vllm_engines() -> None:
    """Release shared judge engines at the end of an evaluation.

    The Pipeline calls this even when a metric fails. Direct JudgeLM callers
    should call it in a finally block after their last batch. Safe to repeat;
    subsequent batches can load a fresh engine.
    """
    while _SHARED_VLLM_ENGINES:
        _, (engine, _) = _SHARED_VLLM_ENGINES.popitem()
        _shutdown_vllm_engine(engine)


def _load_vllm_judge(model: str, options: VllmBackendOptions) -> tuple:
    """Return ``(engine, tokenizer)``, reusing a shared engine when ``share_engine`` allows it."""
    from vllm import LLM

    kwargs = _vllm_engine_kwargs(model, options)
    key = json.dumps(kwargs, sort_keys=True, default=str)
    if options.share_engine and key in _SHARED_VLLM_ENGINES:
        return _SHARED_VLLM_ENGINES[key]
    # Only one shared engine at a time: a judge on another model takes the GPU.
    cleanup_shared_vllm_engines()

    tokenizer = vllm_get_tokenizer(model, tokenizer_mode="auto")
    loaded = (LLM(**kwargs), tokenizer)
    if options.share_engine:
        _SHARED_VLLM_ENGINES[key] = loaded
    return loaded


def _recommended_sampling(engine) -> dict | None:
    """The sampling fields the model's generation_config sets, or None if unknown."""
    try:
        return dict(engine.llm_engine.model_config.get_diff_sampling_param())
    except Exception:
        return None


def _vllm_judge_sampling_params(engine, max_tokens: int, options: VllmBackendOptions):
    from vllm import SamplingParams

    if options.temperature is not None and options.top_p is not None:
        return SamplingParams(
            temperature=options.temperature, top_p=options.top_p, max_tokens=max_tokens, seed=options.seed
        )
    # Start from the sampling the model recommends in its generation_config.
    defaults = engine.get_default_sampling_params()
    params = {
        name: getattr(defaults, name)
        for name in (
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repetition_penalty",
            "presence_penalty",
            "frequency_penalty",
        )
    }
    if options.temperature is not None:
        params["temperature"] = options.temperature
    elif (recommended := _recommended_sampling(engine)) is not None and "temperature" not in recommended:
        # vLLM falls back to temperature 1.0: a judge with no recommendation
        # (an instruct model) decodes greedily instead.
        params["temperature"] = 0.0
    if options.top_p is not None:
        params["top_p"] = options.top_p
    return SamplingParams.from_optional(**params, max_tokens=max_tokens, seed=options.seed)


def _reopen_reasoning(rendered_prompt: str, output: str) -> str:
    """Put back the reasoning start tag that a chat template wrote into the prompt.

    Templates that open the reasoning block themselves (Qwen3: ``<think>\n`` after the
    assistant header) leave the trace without its start tag in the generated text, so
    it cannot be told from the answer. With the tag back, a finished trace is a
    complete ``<think>...</think>`` block and a truncated one an unclosed block.
    """
    tail = rendered_prompt.rstrip()
    for start_tag, _ in DEFAULT_REASONING_TAG_PAIRS:
        if tail.endswith(start_tag):
            return start_tag + output
    return output


class JudgeLM:
    """A class representing a judge for evaluating answers using either the chosen backend.

    Attributes:
        model (str): The name of the model.
        templates (Callable): A function taking into account the question, options, answer, and gold and returning the judge prompt.
        process_judge_response (Callable): A function for processing the judge's response.
        judge_backend (Literal["litellm", "openai", "transformers", "tgi", "vllm", "inference-providers"]): The backend for the judge.
        url (str | None): The URL for the OpenAI API.
        api_key (str | None): The API key for the OpenAI API (either OpenAI or HF key).
        max_tokens (int): The maximum number of tokens to generate. Defaults to 512.
        response_format (BaseModel | None): The format of the response from the API, used for the OpenAI and TGI backend.
        hf_provider (Literal["black-forest-labs", "cerebras", "cohere", "fal-ai", "fireworks-ai",
            "inference-providers", "hyperbolic", "nebius", "novita", "openai", "replicate", "sambanova", "together"] | None):
            The HuggingFace provider when using the inference-providers backend.
        backend_options (dict | None): Options for the backend, for litellm (LitellmBackendOptions)
            and vllm (VllmBackendOptions).

    Methods:
        evaluate_answer: Evaluates an answer using the OpenAI API or Transformers library.
        __lazy_load_client: Lazy loads the OpenAI client or Transformers pipeline.
        __call_api: Calls the API to get the judge's response.
        __call_transformers: Calls the Transformers pipeline to get the judge's response.
        __call_vllm: Calls the VLLM pipeline to get the judge's response.
    """

    def __init__(
        self,
        model: str,
        templates: Callable,
        process_judge_response: Callable,
        judge_backend: Literal["litellm", "openai", "transformers", "tgi", "vllm", "inference-providers"],
        url: str | None = None,
        api_key: str | None = None,
        max_tokens: int = 512,
        response_format: BaseModel = None,
        hf_provider: Optional[
            Literal[
                "black-forest-labs",
                "cerebras",
                "cohere",
                "fal-ai",
                "fireworks-ai",
                "inference-providers",
                "hyperbolic",
                "nebius",
                "novita",
                "openai",
                "replicate",
                "sambanova",
                "together",
            ]
        ] = None,
        backend_options: dict | None = None,
    ):
        self.model = model
        self.template = templates

        self.API_MAX_RETRY = 3
        self.API_RETRY_SLEEP = 1

        self.client = None
        self.pipe = None
        self.process_judge_response = process_judge_response

        self.url = url
        self.api_key = api_key
        self.backend = judge_backend
        self.hf_provider = hf_provider
        self.max_tokens = max_tokens

        self.response_format = response_format if not None else DEFAULT_FORMAT

        self.backend_options = backend_options or {}

        # Override backend options dictionary with the corresponding dataclass to ensure all specified options are valid
        if judge_backend == "litellm":
            self.backend_options = LitellmBackendOptions(**self.backend_options)
        elif judge_backend == "vllm" and not isinstance(self.backend_options, VllmBackendOptions):
            # The vllm judge used to ignore its options: keep ignoring those meant for litellm
            # (e.g. concurrent_requests), while a misspelt vllm option still fails.
            known = {f.name for f in fields(VllmBackendOptions)}
            other = sorted({f.name for f in fields(LitellmBackendOptions)} & set(self.backend_options) - known)
            if other:
                logger.warning(f"Ignoring litellm backend options for the vllm judge: {other}")
            self.backend_options = VllmBackendOptions(
                **{k: v for k, v in self.backend_options.items() if k not in other}
            )
        if judge_backend == "vllm":
            # The engine only loads after generation: fail before it on a bad setting.
            _vllm_extra_kwargs()

        # Validate that hf_provider is specified when using inference-providers backend
        if self.backend == "inference-providers" and self.hf_provider is None:
            raise ValueError("When using 'inference-providers' as backend, you must specify an 'hf_provider'")

    def __lazy_load_client(self):  # noqa: C901
        match self.backend:
            # Both "openai" and "tgi" backends use the OpenAI-compatible API
            # They are handled separately to allow for backend-specific validation and setup
            case "openai" | "tgi":
                raise_if_package_not_available("openai")
                if self.client is None:
                    from openai import OpenAI

                    self.client = OpenAI(
                        api_key=self.api_key if self.url is None else None, base_url=self.url if self.url else None
                    )
                return self.__call_api_parallel

            case "litellm":
                raise_if_package_not_available("litellm")
                return self.__call_litellm

            case "vllm":
                raise_if_package_not_available("vllm")
                # Another judge may have evicted and shut down our shared engine.
                # Resolve the cache on every call rather than trust self.pipe.
                if self.pipe is None or self.backend_options.share_engine:
                    self.pipe, self.tokenizer = _load_vllm_judge(self.model, self.backend_options)
                    self.sampling_params = _vllm_judge_sampling_params(
                        self.pipe, self.max_tokens, self.backend_options
                    )
                return self.__call_vllm

            case "transformers":
                if self.pipe is None:
                    import torch
                    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

                    transformers_model = AutoModelForCausalLM.from_pretrained(
                        self.model, torch_dtype=torch.float16, trust_remote_code=False, device_map="cuda"
                    )
                    tokenizer = AutoTokenizer.from_pretrained(self.model)
                    self.pipe = pipeline(
                        "text-generation",
                        model=transformers_model,
                        tokenizer=tokenizer,
                        max_new_tokens=self.max_tokens,
                    )
                return self.__call_transformers

            case "inference-providers":
                from huggingface_hub import AsyncInferenceClient

                self.client = AsyncInferenceClient(token=self.api_key, base_url=self.url, provider=self.hf_provider)
                return self.__call_hf_inference_async

            case _:
                raise ValueError(f"Unsupported backend: {self.backend}")

    def dict_of_lists_to_list_of_dicts(self, dict_of_lists):
        """Transform a dictionary of lists into a list of dictionaries.

        Each dictionary in the output list will contain one element from each list in the input dictionary,
        with the same keys as the input dictionary.

        Args:
            dict_of_lists: A dictionary where each value is a list.
                           All lists are expected to have the same length.

        Returns:
            A list of dictionaries.

        Example:
            >>> dict_of_lists_to_list_of_dicts({'k': [1, 2, 3], 'k2': ['a', 'b', 'c']})
            [{'k': 1, 'k2': 'a'}, {'k': 2, 'k2': 'b'}, {'k': 3, 'k2': 'c'}]
        """
        # Check if input is empty
        if not dict_of_lists:
            return None

        # Get all list lengths to ensure they match
        list_lengths = [len(values) for values in dict_of_lists.values()]

        # Ensure all lists have the same length
        if len(set(list_lengths)) > 1:
            raise ValueError("All lists in the input dictionary must have the same length")

        # Get the length of the lists
        n = list_lengths[0] if list_lengths else 0

        # Create list of dictionaries
        result = []
        for i in range(n):
            new_dict = {key: values[i] for key, values in dict_of_lists.items()}
            result.append(new_dict)

        return result

    def evaluate_answer_batch(
        self,
        questions: list[str],
        answers: list[str],
        options: list[list[str]] | list[None],
        golds: list[str] | list[None],
        **kwargs,
    ):
        try:
            judge_function = self.__lazy_load_client()

            kwargss = self.dict_of_lists_to_list_of_dicts(kwargs)
            if kwargss is None:
                kwargss = [{} for _ in range(len(questions))]

            prompts = [
                self.template(question=q, answer=a, options=o, gold=g, **k)
                for q, a, o, g, k in zip(questions, answers, options, golds, kwargss)
            ]
            responses = judge_function(prompts)
            scores = [self.process_judge_response(response) for response in responses]
            return scores, prompts, responses
        finally:
            if self.pipe is not None and self.backend == "vllm":
                if not self.backend_options.share_engine:
                    _shutdown_vllm_engine(self.pipe)
                # The cache owns shared engines between batches. Judges must not
                # retain them after pipeline cleanup or eviction by another model.
                self.pipe = None
                self.tokenizer = None

    def evaluate_answer(self, question: str, answer: str, options: list[str] | None = None, gold: str | None = None):
        """Evaluates an answer using either Transformers or OpenAI API.

        Args:
            question (str): The prompt asked to the evaluated model.
            answer (str): Answer given by the evaluated model.
            options (list[str] | None): Optional list of answer options.
            gold (str | None): Optional reference answer.

        Returns:
            A tuple containing the score, prompts, and judgment.
        """
        # lazy loading of the pipeline
        judge_function = self.__lazy_load_client()
        prompt = self.template(question=question, options=options, answer=answer, gold=gold)
        response = judge_function(prompt)
        score = self.process_judge_response(response)

        return score, prompt, response

    def __reopen_transformers_reasoning(self, chat, output):
        # As for vllm: put back a reasoning start tag the chat template opened in the
        # prompt, so that a trace cut by the budget is an unclosed block, not an answer.
        try:
            rendered = self.pipe.tokenizer.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
        except Exception:
            return output
        return _reopen_reasoning(rendered, output) if isinstance(rendered, str) else output

    def __call_transformers(self, prompt):
        if not prompt:
            return []
        single_chat = isinstance(prompt[0], dict)
        responses = self.pipe(prompt)
        if single_chat:
            return self.__reopen_transformers_reasoning(prompt, responses[0]["generated_text"][-1]["content"])
        return [
            self.__reopen_transformers_reasoning(chat, response[0]["generated_text"][-1]["content"])
            for chat, response in zip(prompt, responses)
        ]

    def __call_vllm(self, prompt):
        # add_generation_prompt=True opens the assistant turn so the model answers instead of derailing.
        # Render each chat to a STRING (tokenize=False) and let vLLM tokenize it. Passing token ids is
        # fragile: apply_chat_template(tokenize=True) may return a BatchEncoding (not a plain list[int])
        # depending on the tokenizer, and vLLM then chokes ("'>' not supported between str and int").
        template_kwargs = self.backend_options.chat_template_kwargs or {}
        rendered = [
            self.tokenizer.apply_chat_template(p, add_generation_prompt=True, tokenize=False, **template_kwargs)
            for p in prompt
        ]
        output = self.pipe.generate(
            rendered,
            sampling_params=self.sampling_params,
            use_tqdm=True,
        )
        return [_reopen_reasoning(r, out.outputs[0].text) for r, out in zip(rendered, output)]

    def __call_litellm(self, prompts):  # noqa: C901
        import litellm

        if self.backend_options.caching:
            from litellm.caching.caching import Cache, LiteLLMCacheType

            litellm.cache = Cache(type=LiteLLMCacheType.DISK)

        # Automatically drop parameters that are not supported by the currently used inference API
        litellm.drop_params = True

        def __call_api(prompt):
            error_message = "ERROR: Failed to get response from the API."
            for _ in range(self.API_MAX_RETRY):
                try:
                    max_new_tokens = self.max_tokens

                    is_reasoning_model = "o1" in self.model or "o3" in self.model or "R1" in self.model
                    if is_reasoning_model and self.backend_options.increase_max_tokens_for_reasoning:
                        max_new_tokens = min(max_new_tokens * 10, 32000)

                    kwargs = {
                        "model": self.model,
                        "messages": prompt,
                        "n": 1,
                        "caching": True,
                    }
                    if max_new_tokens is not None:
                        kwargs["max_tokens"] = max_new_tokens
                    if self.url is not None:
                        kwargs["api_base"] = self.url
                    if self.api_key is not None:
                        kwargs["api_key"] = self.api_key

                    response = litellm.completion(**kwargs)
                    text = response.choices[0].message.content
                    if not text or text == error_message:
                        kwargs["caching"] = False
                        response = litellm.completion(**kwargs)
                        text = response.choices[0].message.content
                        if not text or text == error_message:
                            # Just return an error response if the second attempt fails too
                            logger.error(f"Failed to get response from the API for prompt: {prompt}")
                            return error_message
                    return text
                except Exception as e:
                    logger.warning(f"{type(e), e}")
                    time.sleep(self.API_RETRY_SLEEP)
            return error_message

        results = []
        with ThreadPoolExecutor(self.backend_options.concurrent_requests) as executor:
            for entry in tqdm(executor.map(__call_api, prompts), total=len(prompts)):
                results.append(entry)

        if None in results:
            raise ValueError("Some entries are not annotated due to errors in annotate_p, please inspect and retry.")

        return results

    def __call_hf_inference_async(self, prompts):
        async def run_all() -> list[str]:
            """Wrap inference call into function"""
            tasks = (self.__call_hf_inference(prompt) for prompt in prompts)
            return await tqdm_asyncio.gather(*tasks, desc="HF inference", total=len(prompts))

        try:
            loop = asyncio.get_running_loop()
            logger.debug("Exting event loop is found, using loop.create_task")
            result = loop.run_until_complete(run_all())
        except RuntimeError:
            logger.debug("No running event loop found, using asyncio.run")
            result = asyncio.run(run_all())

        if None in result:
            logger.warning("None found in inference results")

        return result

    async def __call_hf_inference(self, prompt):
        self.client: AsyncInferenceClient
        for _ in range(self.API_MAX_RETRY):
            try:
                response = await self.client.chat_completion(
                    model=self.model,
                    messages=prompt,
                    max_tokens=self.max_tokens,
                )
                return response.choices[0].message.content
            except (InferenceTimeoutError, HTTPError) as e:
                logger.warning(f"HTTP error during HF inference: {e}")
                await asyncio.sleep(self.API_RETRY_SLEEP)
            except Exception as e:
                logger.warning(f"Unexpected error during HF inference: {e}")
                await asyncio.sleep(self.API_RETRY_SLEEP)

        raise Exception("Failed to get response from the HF API")

    def __call_api_parallel(self, prompts):
        results = []
        with ThreadPoolExecutor(10) as executor:
            for entry in tqdm(executor.map(self.__call_api, prompts), total=len(prompts)):
                results.append(entry)

        if None in results:
            raise ValueError("Some entries are not annotated due to errors in annotate_p, please inspect and retry.")

        return results

    def __call_api(self, prompt):
        for _ in range(self.API_MAX_RETRY):
            try:
                # Base model
                response = self.client.beta.chat.completions.parse(
                    model=self.model,
                    messages=as_list(prompt),
                    response_format=self.response_format,
                    max_tokens=self.max_tokens,
                    temperature=0.0,
                    n=1,
                )
                answer = response.choices[0].message.parsed
                return answer
            except TypeError:
                try:
                    # Finetune
                    response = self.client.chat.completions.create(
                        model=self.model,
                        messages=as_list(prompt),
                        response_format=self.response_format,
                        max_tokens=self.max_tokens,
                        n=1,
                    )
                    text = response.choices[0].message.content
                    return text
                except Exception as e:
                    logger.warning(f"{type(e), e}")
                    time.sleep(self.API_RETRY_SLEEP)
            except Exception as e:
                logger.warning(f"{type(e), e}")
                time.sleep(self.API_RETRY_SLEEP)

        raise Exception("Failed to get response from the API")

    def __str__(self) -> str:
        return f"Model: {self.model}, Judge Backend: {self.backend}, URL: {self.url}"
