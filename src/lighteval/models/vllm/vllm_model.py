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
import copy
import gc
import itertools
import logging
import math
import os
import re
import time
import uuid
from typing import Coroutine, Optional

import torch
from packaging.version import Version
from pydantic import NonNegativeFloat, NonNegativeInt, PositiveInt, model_validator
from tqdm import tqdm

from lighteval.data import GenerativeTaskDataset, LoglikelihoodDataset
from lighteval.models.abstract_model import LightevalModel, ModelConfig
from lighteval.models.loop_stop import LoopMonitor, LoopStopConfig
from lighteval.models.model_output import ModelResponse
from lighteval.models.thinking import (
    DEFAULT_THINKING_BUDGET,
    ThinkingGenSample,
    channel_output_text,
    channel_reasoning_ids,
    ensure_reasoning_tags_decodable,
    resolve_is_thinking_model,
    resolve_reasoning_spec,
    resolve_reasoning_tags,
    thinking_answer_budget,
    two_phase_generate,
)
from lighteval.models.utils import _simplify_name, uses_chat_template
from lighteval.tasks.prompt_manager import PromptManager
from lighteval.tasks.requests import Doc, SamplingMethod
from lighteval.utils.cache_management import SampleCache, cached
from lighteval.utils.imports import is_package_available, requires, vllm_get_tokenizer


logger = logging.getLogger(__name__)


def _model_uses_mistral_tokenizer(model_name: str, revision: str = "main") -> bool:
    """Whether a model ships a ``tekken.json`` tokenizer file.

    transformers v5 routes any model that ships a ``tekken.json`` to its
    ``MistralCommonBackend`` tokenizer, which is incompatible with vLLM's
    ``tokenizer_mode="auto"`` path (it has no ``is_fast`` attribute). For these
    models vLLM must use its native ``tokenizer_mode="mistral"`` instead.

    The check is local-only (no network), so it is safe under ``HF_HUB_OFFLINE``.
    """
    return _local_model_file(model_name, "tekken.json", revision) is not None


def _local_model_file(model_name: str, filename: str, revision: str = "main") -> Optional[str]:
    """Path of a model file in a local directory or in the local HF cache, without network access."""
    # Local directory: look for the file directly.
    if os.path.isdir(model_name):
        path = os.path.join(model_name, filename)
        return path if os.path.isfile(path) else None
    # Hub repo id: look in the local HF cache (resolves the revision ref offline).
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(model_name, filename, revision=revision)
        return cached if isinstance(cached, str) else None
    except Exception as e:  # pragma: no cover - detection must never be fatal
        logger.debug("Could not look for %s of %s: %s", filename, model_name, e)
        return None


def _mistral_default_system_prompt(model_name: str, revision: str = "main") -> Optional[str]:
    """Default system prompt that the model's HF chat template adds when none is given, if any.

    vLLM's ``tokenizer_mode="mistral"`` renders conversations with mistral_common, which does not
    add the default system message defined in the model's ``chat_template.jinja`` (e.g. the
    Ministral-3 Reasoning prompt that makes the model reason in ``[THINK]...[/THINK]``). Render that
    template for a single user message, as the HF tokenizer would, and return its system part.
    """
    path = _local_model_file(model_name, "chat_template.jinja", revision)
    if path is None:
        return None
    try:
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        def raise_exception(message):
            raise ValueError(message)

        env = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
        )
        env.globals["raise_exception"] = raise_exception
        env.globals["strftime_now"] = lambda fmt: time.strftime(fmt)
        with open(path) as f:
            rendered = env.from_string(f.read()).render(
                messages=[{"role": "user", "content": "x"}], add_generation_prompt=True, bos_token="", eos_token=""
            )
    except Exception as e:
        logger.warning("Could not render the chat template of %s to find its default system prompt: %s", model_name, e)
        return None
    match = re.search(r"\[SYSTEM_PROMPT\](.*?)\[/SYSTEM_PROMPT\]", rendered, re.S)
    return match.group(1) if match and match.group(1) else None


class _MistralTokenIdsChatTokenizer:
    """vLLM Mistral tokenizer whose ``apply_chat_template`` always returns mistral_common's token ids.

    Lighteval renders a conversation with ``tokenize=False`` and then encodes the result. Older vLLM
    versions (e.g. 0.12) ignore ``tokenize=False`` for Mistral tokenizers and return token ids, which
    the encoding step passes through unchanged. Newer ones (e.g. 0.33) return a string, whose control
    tokens (``<s>``, ``[INST]``, ``[/INST]``, ``</s>``...) the Mistral tokenizer then encodes as plain
    text: the model sees no real turn structure, and with few-shot examples it imitates the textual
    ``</s>[INST]`` and continues with a new user turn. Always tokenizing keeps the native encoding,
    in which text such as ``[THINK]`` written in a system prompt also stays plain text. Every other
    attribute is the wrapped tokenizer's.
    """

    def __init__(self, tokenizer):
        object.__setattr__(self, "_tokenizer", tokenizer)

    def __getattr__(self, name):
        return getattr(self._tokenizer, name)

    def __setattr__(self, name, value):
        setattr(self._tokenizer, name, value)

    def __call__(self, *args, **kwargs):
        return self._tokenizer(*args, **kwargs)

    def __len__(self):
        return len(self._tokenizer)

    def apply_chat_template(self, *args, **kwargs):
        kwargs["tokenize"] = True
        ids = self._tokenizer.apply_chat_template(*args, **kwargs)
        if not isinstance(ids, list) and hasattr(ids, "keys") and "input_ids" in ids.keys():
            ids = ids["input_ids"]
        return list(ids)


if is_package_available("vllm"):
    import ray
    from more_itertools import distribute
    from vllm import LLM, RequestOutput, SamplingParams, TokensPrompt
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
    )
    from vllm.v1.engine.async_llm import AsyncEngineArgs, AsyncLLM

    # NOTE: `get_tokenizer` is imported lazily through `vllm_get_tokenizer` (lighteval.utils.imports)
    # because its import path changed across vllm versions (vllm.transformers_utils.tokenizer ->
    # vllm.tokenizers).

    logging.getLogger("vllm").propagate = True
    logging.getLogger("vllm").handlers.clear()

    logging.getLogger("ray").propagate = True
    logging.getLogger("ray").handlers.clear()
else:
    from unittest.mock import Mock

    LLM = SamplingParams = ray = distribute = destroy_distributed_environment = destroy_model_parallel = Mock()
    AsyncLLM = AsyncEngineArgs = RequestOutput = Mock()

os.environ["TOKENIZERS_PARALLELISM"] = "false"

STARTING_BATCH_SIZE = 512


def _filter_vllm_kwargs(kwargs: dict) -> dict:
    """Keep only the kwargs accepted by the installed vLLM ``EngineArgs``.

    vLLM changes its engine arguments across versions (e.g. ``swap_space`` exists up to ~0.23 but was
    removed in 0.27). Passing an argument the installed version does not know crashes ``LLM(**kwargs)``.
    We therefore drop keys that are not ``EngineArgs`` fields for the installed vLLM. This never drops
    a valid argument (only ones the running version does not have), and if ``EngineArgs`` cannot be
    introspected (unknown layout) it returns the kwargs unchanged — so it is a no-op on older vLLM.
    """
    try:
        import dataclasses

        from vllm.engine.arg_utils import EngineArgs

        valid = {f.name for f in dataclasses.fields(EngineArgs)}
        dropped = sorted(k for k in kwargs if k not in valid)
        if dropped:
            logger.warning(
                "Dropping vLLM engine arg(s) not accepted by the installed vLLM version: %s. "
                "If you rely on any of these, check whether they were renamed/removed in your vLLM.",
                ", ".join(dropped),
            )
        return {k: v for k, v in kwargs.items() if k in valid}
    except Exception:
        return kwargs


def _ended_at_eos(finish_reason: Optional[str], stop_reason, own_stop_token_ids) -> bool:
    """Whether a vLLM generation ended because the model emitted an end-of-sequence token.

    vLLM reports finish_reason "stop" for any stop. The model's primary EOS gives no stop_reason, but
    the other ``eos_token_id`` of its ``generation_config.json`` (e.g. Luciole's ``</s>`` next to
    ``<|im_end|>``, Olmo-3's ``<|endoftext|>``) are added to ``stop_token_ids`` and reported as
    stop_reason. So a stop is an EOS unless it is on one of our own stops: a stop string (always
    ours) or one of ``own_stop_token_ids`` (e.g. a special reasoning end tag like Mistral
    ``[/THINK]``). Hitting the budget gives finish_reason "length".
    """
    if finish_reason != "stop":
        return False
    if stop_reason is None:
        return True
    return isinstance(stop_reason, int) and stop_reason not in own_stop_token_ids


class _StreamedReasoning:
    """State of one reasoning generated by `generate_with_loop_stop`."""

    def __init__(self, loop_stop: LoopStopConfig, own_stop_token_ids: frozenset = frozenset()):
        self.monitor = LoopMonitor(loop_stop)
        self.own_stop_token_ids = own_stop_token_ids
        self.text = ""
        self.token_ids: list[int] = []
        self.finish_reason: Optional[str] = None
        self.stop_reason = None
        self.loop_stopped = False
        self.done = False

    def to_sample(self) -> ThinkingGenSample:
        return ThinkingGenSample(
            text=self.text,
            token_ids=list(self.token_ids),
            ended_at_eos=_ended_at_eos(self.finish_reason, self.stop_reason, self.own_stop_token_ids),
            hit_max_tokens=self.finish_reason == "length",
            loop_stopped=self.loop_stopped,
        )


def _add_loop_stop_requests(
    llm, inputs: list[list[int]], sampling_params, loop_stop: LoopStopConfig, states: dict
) -> list:
    """Add the requests of `generate_with_loop_stop` to the engine, as ``LLM.generate`` would.

    Fills ``states`` (by request id) as requests are added, so that they can be aborted if adding
    the next one fails, and returns the states grid per input.
    """
    from vllm.sampling_params import RequestOutputKind

    engine = llm.llm_engine
    # Recent vLLM renders prompts before adding them to the engine (LLM.generate does the same).
    render = getattr(llm, "_preprocess_cmpl_one", None)
    prefix = f"lighteval-loop-stop-{uuid.uuid4().hex}"
    # Our own stop token ids, before vLLM adds the model's other EOS ids to a request's copy.
    own_stop_token_ids = frozenset(sampling_params.stop_token_ids or ())
    grid: list[list[_StreamedReasoning]] = []
    for i, prompt_ids in enumerate(inputs):
        row = []
        for j in range(sampling_params.n):
            # Like vLLM for n > 1: one single-sample request per sample, seed + index if seeded.
            params = copy.copy(sampling_params)
            params.n = 1
            if sampling_params.seed is not None:
                params.seed = sampling_params.seed + j
            params.output_kind = RequestOutputKind.DELTA  # stream new tokens at every step
            prompt = TokensPrompt(prompt_token_ids=list(prompt_ids))
            if render is not None:
                prompt = render(prompt)
            request_id = f"{prefix}-{i}-{j}"
            state = _StreamedReasoning(loop_stop, own_stop_token_ids)
            engine.add_request(request_id, prompt, params)
            states[request_id] = state
            row.append(state)
        grid.append(row)
    return grid


def _run_loop_stop_engine(engine, states: dict, pbar) -> int:
    """Step the engine until every request has ended or been stopped. Returns the number stopped."""
    num_loop_stopped = 0
    while engine.has_unfinished_requests():
        to_abort = []
        for output in engine.step():
            state = states.get(output.request_id)
            if state is None or state.done:
                continue
            completion = output.outputs[0]
            state.text += completion.text
            state.token_ids.extend(completion.token_ids)
            if output.finished:
                # Closed (end tag, EOS) or out of budget: never cut a generation that has ended.
                state.finish_reason = completion.finish_reason
                state.stop_reason = completion.stop_reason
                state.done = True
                pbar.update(1)
            elif state.monitor.update(len(state.token_ids), lambda _k, st=state: st.text) is not None:
                state.loop_stopped = True
                state.done = True
                to_abort.append(output.request_id)
                num_loop_stopped += 1
                pbar.update(1)
        if to_abort:
            engine.abort_request(to_abort)
    return num_loop_stopped


def generate_with_loop_stop(
    llm, inputs: list[list[int]], sampling_params, loop_stop: LoopStopConfig, use_tqdm: bool = True
) -> list[list[ThinkingGenSample]]:
    """Generate with vLLM, stopping the generations that loop as soon as the loop is confirmed.

    This reproduces ``llm.generate(...)`` (the same requests, added in the same order, run by the
    same engine loop) but drives the engine step by step: each request streams its new tokens, the
    loop checks of `LoopMonitor` run every ``loop_stop.interval`` tokens, and a request confirmed as
    looping is aborted while the others keep running. Nothing is re-submitted, so a generation that
    is not stopped is produced exactly as by ``llm.generate`` given the same batch.

    Like vLLM, ``n > 1`` is expanded into ``n`` single-sample requests, with ``seed + index`` when a
    seed is set. Relies only on the offline engine API that ``LLM.generate`` itself uses
    (``add_request``, ``step``, ``abort_request``, ``has_unfinished_requests``), stable since
    vLLM 0.10. Returns one list of samples per input, in input order.
    """
    engine = llm.llm_engine
    if engine.has_unfinished_requests():
        raise RuntimeError("The vLLM engine has unfinished requests: cannot run loop-stopping generation.")
    states: dict[str, _StreamedReasoning] = {}
    pbar = None
    try:
        grid = _add_loop_stop_requests(llm, inputs, sampling_params, loop_stop, states)
        pbar = tqdm(total=len(states), desc="Reasoning (with loop stopping)", disable=not use_tqdm)
        num_loop_stopped = _run_loop_stop_engine(engine, states, pbar)
    except BaseException:
        # Leave the engine clean for the next calls, then re-raise.
        _abort_pending(engine, states)
        raise
    finally:
        if pbar is not None:
            pbar.close()

    unfinished = sum(not state.done for state in states.values())
    if unfinished:
        raise RuntimeError(f"{unfinished} loop-stopping requests ended without a final output.")
    logger.info(f"Loop stopping: {num_loop_stopped}/{len(states)} reasoning traces stopped in a loop.")
    return [[state.to_sample() for state in row] for row in grid]


def _abort_pending(engine, states: dict) -> None:
    """Best-effort abort of the requests still running after an error (including partially added ones)."""
    pending = [request_id for request_id, state in states.items() if not state.done]
    try:
        if pending:
            engine.abort_request(pending)
        elif engine.has_unfinished_requests():
            logger.warning("The vLLM engine still has unfinished requests after an error.")
    except Exception as e:  # pragma: no cover - best effort cleanup
        logger.warning(f"Could not abort pending vLLM requests after an error: {e}")


def _infer_vllm_max_length(model) -> Optional[int]:
    """Read the model's max sequence length from a vLLM engine, across vLLM versions.

    The attribute path moved between the V0 engine (``model.llm_engine.model_config``) and the
    V1 engine (``model.model_config``; newer builds also drop ``max_seq_len_to_capture``). We try
    the known locations in the historical order of preference and fall back to ``None`` (leaving
    ``max_length`` unset, with truncation disabled) instead of crashing on an unknown layout.
    """
    for holder in (getattr(model, "llm_engine", None), model):
        model_config = getattr(holder, "model_config", None)
        if model_config is None:
            continue
        for attr in ("max_seq_len_to_capture", "max_model_len"):
            value = getattr(model_config, attr, None)
            if value:
                return int(value)
    return None


class VLLMModelConfig(ModelConfig):
    """Configuration class for VLLM inference engine.

    This configuration is used to load and configure models using the VLLM inference engine,
    which provides high-performance inference for large language models with features like
    PagedAttention, continuous batching, and efficient memory management.

    vllm doc: https://docs.vllm.ai/en/v0.7.1/serving/engine_args.html

    Attributes:
        model_name (str):
            HuggingFace Hub model ID or path to the model to load.
        tokenizer (str | None):
            HuggingFace Hub model ID or path to the tokenizer to load.
        revision (str):
            Git revision of the model. Defaults to "main".
        dtype (str):
            Data type for model weights. Defaults to "bfloat16". Options: "float16", "bfloat16", "float32".
        tensor_parallel_size (PositiveInt):
            Number of GPUs to use for tensor parallelism. Defaults to 1.
        data_parallel_size (PositiveInt):
            Number of GPUs to use for data parallelism. Defaults to 1.
        pipeline_parallel_size (PositiveInt):
            Number of GPUs to use for pipeline parallelism. Defaults to 1.
        prefill_context_parallel_size (PositiveInt):
            Number of GPUs to use for prefill context parallelism. Splits long sequences across GPUs
            during the prefill phase, reducing peak KV-cache memory. Requires vllm >= 0.15.0 and an
            attention backend that sets supports_pcp=True (not available in vllm 0.15.1).
            Increases total GPU count by this factor. Defaults to 1 (disabled).
        decode_context_parallel_size (PositiveInt):
            Number of context parallel groups for the decode phase. Shards the KV cache along
            the token dimension, reusing the existing TP GPUs (does not require extra GPUs).
            tensor_parallel_size must be divisible by this value. Requires vllm >= 0.15.0.
            Defaults to 1 (disabled).
        gpu_memory_utilization (NonNegativeFloat):
            Fraction of GPU memory to use. Lower this if running out of memory. Defaults to 0.9.
        enable_prefix_caching (bool):
            Whether to enable prefix caching to speed up generation. May use more memory. Should be disabled for LFM2. Defaults to True.
        max_model_length (PositiveInt | None):
            Maximum sequence length for the model. If None, automatically inferred.
            Reduce this if encountering OOM issues (4096 is usually sufficient).
        quantization (str | None):
            Quantization method.
        load_format (str | None):
            The format of the model weights to load. choices: auto, pt, safetensors, npcache, dummy, tensorizer, sharded_state, gguf, bitsandbytes, mistral, runai_streamer.
        engine_kwargs (dict | None):
            Extra keyword arguments passed as-is to the vLLM engine (``EngineArgs``), overriding the
            ones lighteval sets, e.g. ``engine_kwargs={mamba_ssm_cache_dtype:float32}`` for hybrid
            models that need a float32 Mamba state (OVHaiLLM Olala: a bf16 state makes long generations
            degrade into repetition loops). Arguments unknown to the installed vLLM are dropped.
        swap_space (PositiveInt):
            CPU swap space size in GiB per GPU. Defaults to 4.
        seed (NonNegativeInt):
            Random seed for reproducibility. Defaults to 1234.
        trust_remote_code (bool):
            Whether to trust remote code when loading models. Defaults to False.
        add_special_tokens (bool):
            Whether to add special tokens during tokenization. Defaults to True.
        multichoice_continuations_start_space (bool):
            Whether to add a space before multiple choice continuations. Defaults to True.
        pairwise_tokenization (bool):
            Whether to tokenize context and continuation separately for loglikelihood evals. Defaults to False.
        max_num_seqs (PositiveInt):
            Maximum number of sequences per iteration. Controls batch size at prefill stage. Defaults to 128.
        max_num_batched_tokens (PositiveInt):
            Maximum number of tokens per batch. Defaults to 2048.
        subfolder (str | None):
            Subfolder within the model repository. Defaults to None.
        is_async (bool):
            Whether to use the async version of VLLM. Defaults to False.
        override_chat_template (bool):
            If True, we force the model to use a chat template. If alse, we prevent the model from using
            a chat template. If None, we use the default (true if present in the tokenizer, false otherwise)
        mistral_default_system_prompt (bool):
            For Mistral models with a ``tekken.json`` tokenizer (run with vLLM's ``tokenizer_mode="mistral"``),
            whether to use the default system prompt of the model's HF chat template when no system prompt is
            given (mistral_common does not add it). Set to False to send no system prompt, as mistral_common
            (and EuroEval) do. Defaults to True.
        generation_parameters (GenerationParameters, optional, defaults to empty GenerationParameters):
            Configuration parameters that control text generation behavior, including
            temperature, top_p, max_new_tokens, etc.
        system_prompt (str | None, optional, defaults to None): Optional system prompt to be used with chat models.
            This prompt sets the behavior and context for the model during evaluation.
        cache_dir (str, optional, defaults to "~/.cache/huggingface/lighteval"): Directory to cache the model.

    Example:
        ```python
        config = VLLMModelConfig(
            model_name="meta-llama/Llama-3.1-8B-Instruct",
            tensor_parallel_size=2,
            gpu_memory_utilization=0.8,
            max_model_length=4096,
            generation_parameters=GenerationParameters(
                temperature=0.7,
                max_new_tokens=100
            )
        )
        ```
    """

    model_name: str
    tokenizer: str | None = None
    revision: str = "main"  # revision of the model
    dtype: str = "bfloat16"
    tensor_parallel_size: PositiveInt = 1  # how many GPUs to use for tensor parallelism
    data_parallel_size: PositiveInt = 1  # how many GPUs to use for data parallelism
    pipeline_parallel_size: PositiveInt = 1  # how many GPUs to use for pipeline parallelism
    prefill_context_parallel_size: PositiveInt = 1  # context parallelism for prefill phase (requires vllm >= 0.15.0)
    decode_context_parallel_size: PositiveInt = 1  # context parallelism for decode phase (requires vllm >= 0.15.0)

    @model_validator(mode="after")
    def validate_context_parallelism(self) -> "VLLMModelConfig":
        if self.decode_context_parallel_size > 1:
            if self.tensor_parallel_size % self.decode_context_parallel_size != 0:
                raise ValueError(
                    f"tensor_parallel_size ({self.tensor_parallel_size}) must be divisible by "
                    f"decode_context_parallel_size ({self.decode_context_parallel_size})."
                )
        return self

    gpu_memory_utilization: NonNegativeFloat = 0.9  # lower this if you are running out of memory
    enable_prefix_caching: bool = None  # whether to enable prefix caching to speed up generation. May use more memory. Should be disabled for LFM2
    max_model_length: PositiveInt | None = (
        None  # maximum length of the model, ussually infered automatically. reduce this if you encouter OOM issues, 4096 is usually enough
    )
    quantization: str | None = None
    load_format: str | None = None
    engine_kwargs: dict | None = None  # extra vLLM EngineArgs, e.g. {"mamba_ssm_cache_dtype": "float32"}
    swap_space: PositiveInt = 4  # CPU swap space size (GiB) per GPU.
    seed: NonNegativeInt = 1234
    trust_remote_code: bool = False
    add_special_tokens: bool = True
    multichoice_continuations_start_space: bool = (
        True  # whether to add a space at the start of each continuation in multichoice generation
    )
    pairwise_tokenization: bool = False  # whether to tokenize the context and continuation separately or together.
    max_num_seqs: PositiveInt = 128  # maximum number of sequences per iteration; This variable and `max_num_batched_tokens` effectively control the batch size at prefill stage. See https://github.com/vllm-project/vllm/issues/2492 for detailed explaination.
    max_num_batched_tokens: PositiveInt = 2048  # maximum number of tokens per batch
    subfolder: str | None = None
    is_async: bool = False  # Whether to use the async version or sync version of the model
    override_chat_template: bool = None
    mistral_default_system_prompt: bool = True


def _structured_outputs(grammar):
    """vLLM `StructuredOutputsParams` for a task's `generation_grammar`, or None without grammar.

    The grammar follows `huggingface_hub.TextGenerationInputGrammarType` (`type` and `value`, as an
    object or a dict): `json` / `json_schema` constrain the output to a JSON schema, `regex` to a
    regular expression.
    """
    if grammar is None:
        return None
    from vllm.sampling_params import StructuredOutputsParams

    kind = grammar["type"] if isinstance(grammar, dict) else grammar.type
    value = grammar["value"] if isinstance(grammar, dict) else grammar.value
    if kind in ("json", "json_schema"):
        return StructuredOutputsParams(json=value)
    if kind == "regex":
        return StructuredOutputsParams(regex=value)
    raise ValueError(f"Unsupported generation grammar type for vLLM: {kind!r}")


def cap_generation_budget(max_new_tokens: int | None, max_length: int | None, prompt_lengths: list[int]) -> int | None:
    """Cap a generation budget that alone fills the model's context, so that the prompts still fit.

    A budget of at least ``max_length`` (e.g. 16k new tokens on an 8k model) leaves no room for the
    prompt, which would make the context truncation fail: it is reduced to what fits after the
    longest prompt. Smaller budgets are returned unchanged (the context may then be truncated).
    """
    if not max_new_tokens or max_length is None or max_new_tokens < max_length or not prompt_lengths:
        return max_new_tokens
    longest = max(prompt_lengths)
    if longest >= max_length:
        return max_new_tokens
    logger.warning(
        f"{max_new_tokens=} does not fit in {max_length=} with a prompt of {longest} tokens: "
        f"the generation is capped to {max_length - longest} tokens."
    )
    return max_length - longest


@requires("vllm")
class VLLMModel(LightevalModel):
    def __init__(
        self,
        config: VLLMModelConfig,
    ):
        """Initializes a HuggingFace `AutoModel` and `AutoTokenizer` for evaluation."""
        self.config = config
        self.use_chat_template = uses_chat_template(
            model_name=config.model_name,
            revision=config.revision,
            override_chat_template=config.override_chat_template,
        )
        self.data_parallel_size = config.data_parallel_size
        self.tensor_parallel_size = config.tensor_parallel_size
        self.pipeline_parallel_size = config.pipeline_parallel_size
        self.prefill_context_parallel_size = config.prefill_context_parallel_size
        self._add_special_tokens = config.add_special_tokens if config.add_special_tokens is not None else False
        # transformers v5 routes models shipping a `tekken.json` to a tokenizer backend that
        # vLLM's "auto" path can't consume; use vLLM's native "mistral" tokenizer_mode for those.
        self._tokenizer_mode = (
            "mistral"
            if _model_uses_mistral_tokenizer(config.tokenizer or config.model_name, config.revision)
            else "auto"
        )
        if self._tokenizer_mode == "mistral":
            logger.info("Detected a Mistral (tekken) model; using tokenizer_mode='mistral'.")
            # transformers v5 loads these as a MistralCommonBackend tokenizer whose `.chat_template`
            # is None (the template lives in mistral_common, applied natively), so `uses_chat_template`
            # above wrongly returned False and would run the model in completion mode — wrong for these
            # instruct/reasoning models (and it also disables thinking-model detection). They do have a
            # working chat template, so enable it unless the user explicitly set override_chat_template.
            if config.override_chat_template is None and not self.use_chat_template:
                self.use_chat_template = True
                logger.info(
                    "Mistral tekken models carry a chat template via mistral_common; enabling "
                    "use_chat_template (set override_chat_template=False to force completion mode)."
                )
            # mistral_common ignores the default system prompt of the HF chat template: use it as the
            # system prompt unless one is given. Set on the config, so it is logged with the results
            # and changes the sample-cache key.
            if self.use_chat_template and config.system_prompt is None and config.mistral_default_system_prompt:
                default_system_prompt = _mistral_default_system_prompt(
                    config.tokenizer or config.model_name, config.revision
                )
                if default_system_prompt is not None:
                    config.system_prompt = default_system_prompt
                    logger.info(
                        "Using the default system prompt of the model's chat template (not applied by "
                        "mistral_common): %r",
                        default_system_prompt[:100] + ("..." if len(default_system_prompt) > 100 else ""),
                    )
        self._tokenizer = self._create_auto_tokenizer(config)

        self._max_length = (
            config.max_model_length
        )  # will be None if the config is None, then defined in _create_auto_model

        # If model_parallel is not set we compare the number of processes with the number of GPUs
        self.model = self._create_auto_model(config)

        # self._device = config.accelerator.device if config.accelerator is not None else "cpu"
        self.multichoice_continuations_start_space = config.multichoice_continuations_start_space

        self.model_name = _simplify_name(config.model_name)
        self.model_sha = ""
        self.precision = config.dtype

        self.pairwise_tokenization = config.pairwise_tokenization

        self.prompt_manager = PromptManager(
            use_chat_template=self.use_chat_template,
            tokenizer=self.tokenizer,
            system_prompt=config.system_prompt,
            enable_thinking=config.enable_thinking,
            chat_template_kwargs=config.chat_template_kwargs,
        )

        # Decide whether to use two-phase thinking generation, so the reasoning
        # (<think>...</think>) and the answer are budgeted separately (see _greedy_until).
        self.is_thinking_model = resolve_is_thinking_model(
            self.tokenizer,
            self.use_chat_template,
            config.enable_thinking,
            config.generation_parameters.thinking_budget is not None,
            config.chat_template_kwargs,
        )
        # How this model delimits reasoning from answer: ``<think>``/``</think>`` by default, Mistral
        # ``[THINK]``/``[/THINK]`` when declared as special tokens, or harmony ``analysis``/``final``
        # channels (e.g. Olala). Drives the two-phase stop/split (see _greedy_until).
        self.reasoning_spec = resolve_reasoning_spec(self.tokenizer)
        self.reasoning_tags = resolve_reasoning_tags(self.tokenizer)  # tag pair, for the check below
        # Channel models: single-phase outputs are re-decoded without the channel names (see _greedy_until).
        self._channel_ids = channel_reasoning_ids(self.tokenizer) if self.reasoning_spec.is_channel else None
        if self.is_thinking_model:
            logger.info(
                "Detected a thinking model: reasoning will be generated with a separate budget "
                f"(thinking_budget={self.config.generation_parameters.thinking_budget or DEFAULT_THINKING_BUDGET}) "
                f"and max_new_tokens/generation_size will apply only to the answer (reasoning delimiter: "
                f"{self.reasoning_spec.label})."
            )
            # vLLM decodes with skip_special_tokens=True by default, which strips special reasoning
            # tags (e.g. Mistral [THINK]/[/THINK]) from the text. vLLM can still stop phase 1 on the
            # tag's token id (see reasoning_stop_config), so that case is handled; fail fast only if
            # the tag is stripped AND there is no token id to stop on. Channel models already stop on
            # the <|channel_end|> token id, so they never hit this.
            if not self.reasoning_spec.is_channel:
                ensure_reasoning_tags_decodable(
                    self.tokenizer, self.reasoning_tags, skip_special_tokens=True, token_id_stop_supported=True
                )

        # Initialize cache for tokenization and predictions
        self._cache = SampleCache(config)

    @property
    def tokenizer(self):
        return self._tokenizer

    def cleanup(self):
        # Explicitly shut down the vLLM engine so that its GPU memory is released before
        # any subsequently loaded engine (e.g. the vLLM LLM-as-judge used by some metrics)
        # tries to allocate. Relying on `del` alone is not enough: with the vLLM V1 engine
        # the worker keeps the allocation until the engine core is shut down, and that
        # teardown can be asynchronous -- so we also wait until the memory is reclaimed.
        if self.model is not None:
            try:
                engine_core = getattr(getattr(self.model, "llm_engine", None), "engine_core", None)
                if engine_core is not None and hasattr(engine_core, "shutdown"):
                    engine_core.shutdown()
                else:
                    logger.warning(
                        "Could not find a vLLM engine_core to shut down explicitly "
                        "(V0 engine or unsupported vLLM version). GPU memory may not be "
                        "released before the next engine loads."
                    )
            except Exception as e:
                logger.warning(f"Could not explicitly shut down the vLLM engine: {e}")

        destroy_model_parallel()
        self.model = None  # drops the only strong reference to the LLM object
        gc.collect()
        ray.shutdown()
        destroy_distributed_environment()
        torch.cuda.empty_cache()

        # Wait until the GPU memory is actually freed (engine teardown may be asynchronous),
        # so the next engine to load sees a clean device instead of failing to allocate.
        # The free-memory heuristic does not work when the GPU is shared with another process
        # or on hardware with unified memory (e.g. DGX Spark). Set
        # LIGHTEVAL_VLLM_SKIP_MEMORY_WAIT=1 to disable the wait in those cases.
        if os.environ.get("LIGHTEVAL_VLLM_SKIP_MEMORY_WAIT"):
            return
        if not torch.cuda.is_available():
            return

        timeout_s = 60
        threshold = 0.7
        device_count = torch.cuda.device_count()
        per_device = []
        for _ in range(timeout_s):
            per_device = [torch.cuda.mem_get_info(d) for d in range(device_count)]
            valid = [(free, total) for free, total in per_device if total > 0]
            if not valid:
                return
            # Use the *minimum* free-ratio across devices so we do not exit early when
            # only device 0 has been reclaimed while a tensor-parallel peer is still busy.
            if min(free / total for free, total in valid) > threshold:
                return
            gc.collect()
            torch.cuda.empty_cache()
            time.sleep(1)

        usage_str = ", ".join(
            f"GPU{d}: {free / total:.0%} free" if total > 0 else f"GPU{d}: n/a"
            for d, (free, total) in enumerate(per_device)
        )
        logger.warning(
            f"vLLM GPU memory was not fully reclaimed within {timeout_s}s after engine "
            f"shutdown (threshold {threshold:.0%} free; current state: {usage_str}). "
            "The next engine to load may OOM. "
            "To skip this wait (e.g. on a GPU shared with another process, or on hardware "
            "with unified memory like DGX Spark), set LIGHTEVAL_VLLM_SKIP_MEMORY_WAIT=1."
        )

    @property
    def add_special_tokens(self):
        return self._add_special_tokens

    @property
    def max_length(self) -> int:
        return self._max_length

    def _create_auto_model(self, config: VLLMModelConfig) -> Optional[LLM]:  # noqa: C901
        """Creates an instance of the pretrained HF model.

        Args:
            config (VLLMModelConfig): The VLLM model configuration.

        Returns:
            Optional[LLM]: The created auto model instance.
        """
        self.model_args = {
            "model": config.model_name,
            "tokenizer_mode": self._tokenizer_mode,
            "gpu_memory_utilization": config.gpu_memory_utilization,
            "enable_prefix_caching": config.enable_prefix_caching,
            "revision": config.revision + (f"/{config.subfolder}" if config.subfolder is not None else ""),
            "dtype": config.dtype,
            "trust_remote_code": config.trust_remote_code,
            "tensor_parallel_size": config.tensor_parallel_size,
            "pipeline_parallel_size": config.pipeline_parallel_size,
            "max_model_len": self._max_length,
            "swap_space": 4,
            "seed": int(config.seed),
            "max_num_seqs": int(config.max_num_seqs),
            "max_num_batched_tokens": int(config.max_num_batched_tokens),
            "enforce_eager": os.environ.get("LIGHTEVAL_ENFORCE_EAGER", "1").strip().lower()
            not in ("0", "false", "no"),
        }
        if os.environ.get("LIGHTEVAL_LIMIT_MM_IMAGE"):
            self.model_args["limit_mm_per_prompt"] = {"image": int(os.environ["LIGHTEVAL_LIMIT_MM_IMAGE"])}
        if os.environ.get("LIGHTEVAL_KV_CACHE_DTYPE"):
            self.model_args["kv_cache_dtype"] = os.environ["LIGHTEVAL_KV_CACHE_DTYPE"]
        if os.environ.get("LIGHTEVAL_MODEL_IMPL"):
            # Force vLLM's model implementation (e.g. "transformers" to serve archs whose native vLLM
            # impl is broken -- Gaperon/Olmo2 with explicit head_dim -- via the HF modeling code on the
            # vLLM engine). Values: "auto" | "vllm" | "transformers".
            self.model_args["model_impl"] = os.environ["LIGHTEVAL_MODEL_IMPL"]
        _hfo = os.environ.get("LIGHTEVAL_HF_OVERRIDES")
        if _hfo:
            import json as _json

            self.model_args.setdefault("hf_overrides", {}).update(_json.loads(_hfo))
        if self._max_length:
            self.model_args.setdefault("hf_overrides", {})["max_position_embeddings"] = self._max_length

        if config.quantization is not None:
            self.model_args["quantization"] = config.quantization
        if config.load_format is not None:
            self.model_args["load_format"] = config.load_format
        if config.engine_kwargs:
            self.model_args.update(config.engine_kwargs)

        if config.prefill_context_parallel_size > 1 or config.decode_context_parallel_size > 1:
            from importlib.metadata import version as get_package_version

            _VLLM_MIN_VERSION_CP = Version("0.15.0")
            _vllm_version = Version(get_package_version("vllm"))
            if _vllm_version < _VLLM_MIN_VERSION_CP:
                raise ValueError(
                    f"Context parallelism (prefill_context_parallel_size / decode_context_parallel_size) "
                    f"requires vllm >= {_VLLM_MIN_VERSION_CP}, but the installed version is {_vllm_version}."
                )
            if config.prefill_context_parallel_size > 1:
                # PCP requires attention backends to set supports_pcp=True. Check this early
                # to avoid failing after several minutes of model loading.
                try:
                    from vllm.v1.attention.backend import AttentionImplBase

                    if not AttentionImplBase.supports_pcp:
                        raise NotImplementedError(
                            f"prefill_context_parallel_size > 1 is not supported by any attention "
                            f"backend in the installed vllm {_vllm_version}. "
                            f"Consider using tensor_parallel_size or decode_context_parallel_size instead."
                        )
                except ImportError:
                    pass  # older vllm layout; let vllm raise its own error
                self.model_args["prefill_context_parallel_size"] = config.prefill_context_parallel_size
            if config.decode_context_parallel_size > 1:
                self.model_args["decode_context_parallel_size"] = config.decode_context_parallel_size

        if config.data_parallel_size > 1:
            self.model_args["distributed_executor_backend"] = "mp"
            self._batch_size = "auto"

            if self._max_length is None:
                # Todo: we will want to manage this automatically - atm this arg must be set at least 2 times (in gen params + model args) for
                # vllm models, which is an issue.
                logger.warning(
                    "The model max_length was not set in the model arguments. Since the model is using data parallelism, it is created later "
                    " with `ray`, so we can't infer the max_length automatically atm. It might raise issues later on: if it does, relaunch your "
                    "run, but set `max_model_length` explicitely in the model args."
                )
            return None

        model = LLM(**_filter_vllm_kwargs(self.model_args))

        # If the max_length can't get extracted from the config, it will be inferred from the model
        # Inferring from the tokenizer will cause vllm to bug for models with mismatches between model
        # config and tk config, like mistralai/Mistral-7B-v0.1
        if self._max_length is None:
            self._max_length = _infer_vllm_max_length(model)

        return model

    def _create_auto_tokenizer(self, config: VLLMModelConfig):
        tokenizer = vllm_get_tokenizer(
            config.tokenizer or config.model_name,  # use HF tokenizer for non-HF models, like GGUF model.
            tokenizer_mode=self._tokenizer_mode,
            trust_remote_code=config.trust_remote_code,
            revision=config.revision,
        )
        if hasattr(tokenizer, "eos_token"):
            tokenizer.pad_token = tokenizer.eos_token
        if self._tokenizer_mode == "mistral":
            tokenizer = _MistralTokenIdsChatTokenizer(tokenizer)
        return tokenizer

    @cached(SamplingMethod.GENERATIVE)
    def greedy_until(
        self,
        docs: list[Doc],
    ) -> list[ModelResponse]:
        """Generates responses using a greedy decoding strategy until certain ending conditions are met.

        Args:
            docs (list[Doc]): List of documents containing the context for generation.

        Returns:
            list[ModelResponse]: list of generated responses.
        """
        return self._greedy_until(docs)

    def _truncate_context(self, inputs: list[list[int]], budget: Optional[int]) -> list[list[int]]:
        """Left-truncate each context so that context + generation budget fits max_length.

        We prefer not to truncate at all (the prompt/few-shot manager is expected to size the
        context), so this only kicks in when the model would otherwise overflow. `budget` is the
        number of tokens generation may add (answer budget, plus reasoning budget for thinking
        models); when None, only the context itself is bounded.
        """
        context_size = len(inputs[0])
        if self.max_length is None:
            logger.warning(
                "The model max_length was not set in the model arguments, so we cannot check if we need to truncate the context."
            )
            return inputs

        if budget is not None:
            if context_size + budget <= self.max_length:
                return inputs
            logger.warning(
                f"{context_size + budget=} which is greater than {self.max_length=}. Truncating context to {self.max_length - budget} tokens."
            )
            context_size = self.max_length - budget
            if context_size < 0:
                logger.critical(
                    f"{context_size=} is less than 0, either reduce the max_new_tokens/thinking_budget or increase model max length."
                )
                raise ValueError("Context size is less than 0.")
        else:
            if context_size <= self.max_length:
                return inputs
            logger.warning(
                f"{context_size=} which is greater than {self.max_length=}. Truncating context to {self.max_length} tokens."
            )
            context_size = self.max_length

        return [input[-context_size:] for input in inputs]

    def _greedy_until(
        self,
        docs: list[Doc],
    ) -> list[ModelResponse]:
        dataset = GenerativeTaskDataset(requests=docs, num_dataset_splits=self.DATASET_SPLITS)
        results = []

        for split in tqdm(
            dataset.splits_iterator(),
            total=dataset.num_dataset_splits,
            desc="Splits",
            position=0,
            disable=False,  # self.disable_tqdm,
        ):
            # For chat models, generation stops with EOS token, so we don't need to specify stop tokens
            if self.use_chat_template:
                stop_tokens = []
            else:
                # NOTE: we are assuming all items in a batch behave similarly (same
                # stop_tokens and max_tokens genrated) which is not necessarily
                # the case! Because of that we only use batch size of 1
                stop_tokens = split[0].stop_sequences or []

            max_new_tokens = self.config.generation_parameters.max_new_tokens or split[0].generation_size
            max_new_tokens = thinking_answer_budget(
                split[0],
                max_new_tokens,
                self.is_thinking_model,
                overridden=bool(self.config.generation_parameters.max_new_tokens),
            )
            num_samples = split[0].num_samples

            context = [self.prompt_manager.prepare_prompt(doc) for doc in split]
            tokenized = self.tokenizer(context, add_special_tokens=self.add_special_tokens)

            # The main question for this step is the following:
            # Would we rather truncate the prompt to allow generation to go to max_new_tokens, at the risk
            # of losing some meaning, or have some generations that are exceedingly short?
            # The choice we go for here is to avoid truncating the prompt if we can, since it
            # should have been managed by the prompt creator/few shot manager if requested by the user.
            inputs = tokenized["input_ids"]

            # For thinking models, max_new_tokens budgets only the answer (after </think>); the
            # reasoning gets its own budget, and the context must leave room for both phases.
            if self.is_thinking_model:
                thinking_budget = self.config.generation_parameters.thinking_budget or DEFAULT_THINKING_BUDGET
                truncation_budget = thinking_budget + (max_new_tokens or 0)
            else:
                thinking_budget = None
                truncation_budget = max_new_tokens
                max_new_tokens = truncation_budget = cap_generation_budget(
                    max_new_tokens, self.max_length, [len(ids) for ids in inputs]
                )

            inputs = self._truncate_context(inputs, truncation_budget)

            if self.is_thinking_model:
                if any(doc.generation_grammar is not None for doc in split):
                    logger.warning(
                        "The generation grammar of the task is not applied to a thinking model (as EuroEval "
                        "does for reasoning models): its answer is generated freely."
                    )
                # Delimit reasoning via the model's reasoning spec: tag pair (stop on the end tag's
                # string and/or token id) or harmony channels (stop phase 1 on <|channel_end|>, re-open
                # the final channel, present the combined text with the canonical </think> delimiter).
                spec = self.reasoning_spec
                results.extend(
                    two_phase_generate(
                        inputs=inputs,
                        context=context,
                        thinking_budget=thinking_budget,
                        answer_budget=max_new_tokens,
                        num_samples=num_samples,
                        generate_fn=self._thinking_generate_fn,
                        close_tag_ids=spec.between_ids,
                        end_tag=spec.text_delimiter,
                        stop_thinking_token_ids=spec.stop_token_ids,
                        stop_thinking_strings=spec.stop_strings,
                        trailing_strip_ids=spec.trailing_strip_ids,
                        trailing_strip_text=spec.trailing_strip_text,
                        loop_stop=LoopStopConfig.from_generation_parameters(self.config.generation_parameters),
                        loop_stop_generate_fn=self._loop_stop_generate_fn,
                        decode_fn=self.tokenizer.decode,
                    )
                )
                continue

            vllm_outputs = self._generate(
                inputs=inputs,
                max_new_tokens=max_new_tokens,
                stop_tokens=stop_tokens,
                returns_logits=False,
                grammars=[doc.generation_grammar for doc in split],
                num_samples=num_samples,
            )

            for i, vllm_output in enumerate(vllm_outputs):
                output_token_ids = [outputs.token_ids for outputs in vllm_output.outputs]
                result = [output.text for output in vllm_output.outputs]
                if self._channel_ids is not None:
                    # The channel delimiters are stripped when decoding but not the channel names
                    # ("finalC" for <|channel_start|>final<|content|>C): keep the answer channel.
                    result = [
                        text
                        if (parsed := channel_output_text(ids, self.tokenizer, self._channel_ids)) is None
                        else parsed
                        for text, ids in zip(result, output_token_ids)
                    ]
                input_token_ids = vllm_output.prompt_token_ids

                cur_response = ModelResponse(
                    input=context[i],
                    text=result,
                    output_tokens=list(output_token_ids),
                    input_tokens=input_token_ids,
                    output_truncated=[out.finish_reason == "length" for out in vllm_output.outputs],
                )
                results.append(cur_response)

        return dataset.get_original_order(results)

    def _thinking_generate_fn(
        self,
        inputs: list[list[int]],
        max_new_tokens: Optional[int],
        stop_tokens: list[str],
        stop_thinking_token_ids: list[int],
        num_samples: int,
    ) -> list[list[ThinkingGenSample]]:
        """Backend primitive for two_phase_generate (see lighteval.models.thinking).

        vLLM already strips the stop string and the stop token id from both the text and the token
        ids, so the samples it returns satisfy the "exclude the stop sequence" contract without extra
        work. ``stop_thinking_token_ids`` is only the reasoning end tag; it lets phase 1 stop on a
        special end tag (e.g. Mistral ``[/THINK]``) that decoding would otherwise strip from the text.
        It is fed to vLLM's native ``SamplingParams.stop_token_ids`` below.
        """
        outputs = self._generate(
            inputs=inputs,
            max_new_tokens=max_new_tokens,
            stop_tokens=stop_tokens,
            stop_token_ids=stop_thinking_token_ids,
            returns_logits=False,
            num_samples=num_samples,
        )
        # A phase-1 sample that ended on EOS (the model finished its turn) skips the answer phase,
        # see two_phase_generate.
        own_stop_token_ids = frozenset(stop_thinking_token_ids or ())
        return [
            [
                ThinkingGenSample(
                    text=sample.text,
                    token_ids=list(sample.token_ids),
                    ended_at_eos=_ended_at_eos(sample.finish_reason, sample.stop_reason, own_stop_token_ids),
                )
                for sample in out.outputs
            ]
            for out in outputs
        ]

    def _generation_sampling_params(
        self,
        max_new_tokens: Optional[int],
        stop_tokens: Optional[list[str]],
        stop_token_ids: Optional[list[int]],
        returns_logits: Optional[bool],
        num_samples: int,
    ) -> "SamplingParams":
        sampling_params = SamplingParams(**self.config.generation_parameters.to_vllm_dict())
        sampling_params.n = num_samples
        sampling_params.max_tokens = max_new_tokens
        sampling_params.stop = stop_tokens
        if stop_token_ids:
            sampling_params.stop_token_ids = stop_token_ids
        sampling_params.logprobs = 1 if returns_logits else 0
        if num_samples > 1 and sampling_params.temperature == 0:
            raise ValueError(
                "num_samples > 1 is not supported with temperature=0, please set temperature > 0 or use non sampling metrics."
            )
        return sampling_params

    def _loop_stop_generate_fn(
        self,
        inputs: list[list[int]],
        max_new_tokens: int,
        stop_tokens: list[str],
        stop_thinking_token_ids: list[int],
        num_samples: int,
        loop_stop: LoopStopConfig,
    ) -> list[list[ThinkingGenSample]]:
        """Reasoning phase with in-flight loop stopping (see `generate_with_loop_stop`).

        Same sampling parameters as `_thinking_generate_fn`; with data parallelism, each Ray worker
        runs the step loop on its own share of the prompts.
        """
        sampling_params = self._generation_sampling_params(
            max_new_tokens, stop_tokens, stop_thinking_token_ids, False, num_samples
        )
        if self.data_parallel_size > 1:

            @ray.remote(
                num_gpus=self.tensor_parallel_size * self.pipeline_parallel_size * self.prefill_context_parallel_size
            )
            def run_one_model(model_args: dict, sampling_params: SamplingParams, requests, loop_stop):
                llm = LLM(**_filter_vllm_kwargs(model_args))
                return generate_with_loop_stop(llm, requests, sampling_params, loop_stop)

            # Same interleaved dispatch and re-ordering as _generate.
            requests = [list(x) for x in distribute(self.data_parallel_size, inputs)]
            object_refs = [run_one_model.remote(self.model_args, sampling_params, req, loop_stop) for req in requests]
            results = ray.get(object_refs)
            ray.shutdown()
            return [
                x
                for x in itertools.chain.from_iterable(itertools.zip_longest(*[list(x) for x in results]))
                if x is not None
            ]
        return generate_with_loop_stop(self.model, inputs, sampling_params, loop_stop)

    def _generate(
        self,
        inputs: list[list[int]],
        max_new_tokens: Optional[int] = None,
        stop_tokens: Optional[list[str]] = None,
        stop_token_ids: Optional[list[int]] = None,
        returns_logits: Optional[bool] = False,
        num_samples: int = 1,
        generate: bool = True,
        grammars: Optional[list] = None,
    ) -> list:
        """Contains the actual logic of the generation.

        `grammars` (optional, one per input) constrains each generation with vLLM's structured outputs
        (see `_structured_outputs`); with any grammar, `sampling_params` becomes one per input.
        """
        if generate:
            sampling_params = self._generation_sampling_params(
                max_new_tokens, stop_tokens, stop_token_ids, returns_logits, num_samples
            )
            if grammars is not None and any(grammar is not None for grammar in grammars):
                per_input = []
                for grammar in grammars:
                    params = copy.copy(sampling_params)
                    params.structured_outputs = _structured_outputs(grammar)
                    per_input.append(params)
                sampling_params = per_input
        else:
            sampling_params = SamplingParams(**self.config.generation_parameters.to_vllm_dict())
            sampling_params.temperature = 0
            sampling_params.prompt_logprobs = 1
            sampling_params.max_tokens = 1
            sampling_params.detokenize = False
            sampling_params.skip_reading_prefix_cache = True  # To avoid issues with logprobs when using prefix caching (see __post_init__ method of SamplingParams)

        if self.data_parallel_size > 1:

            @ray.remote(
                num_gpus=self.tensor_parallel_size * self.pipeline_parallel_size * self.prefill_context_parallel_size
            )
            def run_inference_one_model(model_args: dict, sampling_params, requests):
                llm = LLM(**_filter_vllm_kwargs(model_args))
                return llm.generate(
                    # prompt_token_ids=requests, # vllm 0.10.1
                    [TokensPrompt(prompt_token_ids=request) for request in requests],
                    sampling_params=sampling_params,
                )

            # dispatch requests to all self.data_parallel_size workers, in interleaved fashion
            # interleaved important to balance context lengths across workers
            requests = [list(x) for x in distribute(self.data_parallel_size, inputs)]
            if isinstance(sampling_params, list):
                # Same interleaved distribution as the requests, so each keeps its own parameters.
                params = [list(x) for x in distribute(self.data_parallel_size, sampling_params)]
            else:
                params = [sampling_params] * len(requests)
            inputs = ((self.model_args, p, req) for p, req in zip(params, requests))
            object_refs = [run_inference_one_model.remote(*x) for x in inputs]
            results = ray.get(object_refs)
            # Invoke ray.shutdown() to prevent hang-ups if subsequent calls required.
            ray.shutdown()
            # flatten results
            outputs = [
                x
                for x in itertools.chain.from_iterable(itertools.zip_longest(*[list(x) for x in results]))
                if x is not None
            ]
        else:
            outputs = self.model.generate(
                # prompt_token_ids=inputs, # vllm 0.10.1
                [TokensPrompt(prompt_token_ids=input) for input in inputs],
                sampling_params=sampling_params,
                use_tqdm=True,
            )

        return outputs

    @cached(SamplingMethod.LOGPROBS)
    def loglikelihood(self, docs: list[Doc]) -> list[ModelResponse]:
        return self._loglikelihood_tokens(docs)

    @staticmethod
    def _has_nan_logprob(input_ids: list[int], output) -> bool:
        """Whether any prompt logprob of ``input_ids`` came back as NaN."""
        for token, logprobs in zip(input_ids, output.prompt_logprobs or []):
            if logprobs is not None and token in logprobs and math.isnan(logprobs[token].logprob):
                return True
        return False

    def _rescore_nan_logprobs(self, inputs: list[list[int]], outputs: list) -> list:
        """Re-score the requests whose prompt logprobs contain NaN, first together, then one by one.

        Some vLLM kernels (seen with hybrid Mamba/MoE models such as Olala) occasionally return NaN
        for a few requests of a large batch, depending on the batch composition. The same requests
        score fine in a smaller batch, so only those are re-run.
        """
        bad = [i for i, (inp, out) in enumerate(zip(inputs, outputs)) if self._has_nan_logprob(inp, out)]
        if not bad:
            return outputs
        logger.warning(f"{len(bad)}/{len(inputs)} loglikelihood requests returned NaN logprobs; re-scoring them.")
        for i, out in zip(bad, self._generate([inputs[i] for i in bad], generate=False)):
            outputs[i] = out
        for i in bad:
            if self._has_nan_logprob(inputs[i], outputs[i]):
                outputs[i] = self._generate([inputs[i]], generate=False)[0]
        still_bad = sum(self._has_nan_logprob(inputs[i], outputs[i]) for i in bad)
        if still_bad:
            raise RuntimeError(f"{still_bad} loglikelihood requests still return NaN logprobs after re-scoring.")
        return outputs

    def _loglikelihood_tokens(
        self,
        docs: list[Doc],
    ) -> list[ModelResponse]:
        dataset = LoglikelihoodDataset(requests=docs, num_dataset_splits=1)
        res = []

        for split in tqdm(dataset.splits_iterator()):
            contexts = [self.prompt_manager.prepare_prompt(doc) for doc in split]

            inputs = []
            tokenized_continuations_batch = []
            tokenized_contexts_batch = []

            for context, doc in zip(contexts, split):
                tokenized_contexts, tokenized_continuations = self.tok_encode_pair(
                    context, doc.choices, pairwise=self.pairwise_tokenization
                )
                for tokenized_context, tokenized_continuation in zip(tokenized_contexts, tokenized_continuations):
                    inputs.append(tokenized_context + tokenized_continuation)
                    tokenized_continuations_batch.append(tokenized_continuation)
                    tokenized_contexts_batch.append(tokenized_context)

            # Left truncate the inputs to the maximum length
            if self.max_length:  # can be None if the model is initialized with ray
                inputs = [input[-self.max_length :] for input in inputs]
            outputs = self._rescore_nan_logprobs(inputs, list(self._generate(inputs, generate=False)))

            # # Fix the effect of prefix caching on logprobs
            # for i, output in enumerate(outputs):
            #     logprobs = output.prompt_logprobs
            #     prefix_maxindex = -1
            #     for j, logprob in enumerate(logprobs):
            #         if isinstance(logprob, dict) and len(logprob) == 1 and next(iter(logprob.values())).logprob == 0.0:
            #             prefix_maxindex = j
            #     if prefix_maxindex > 0:
            #         has_found = False
            #         # Search the sequence that has the same prefix
            #         prefix = inputs[i][:prefix_maxindex+1]
            #         for k in range(i - 1, -1, -1):
            #             if inputs[k][:prefix_maxindex+1] == prefix:
            #                 has_found = True
            #                 for j in range(prefix_maxindex+1):
            #                     logprobs[j] = outputs[k].prompt_logprobs[j]
            #                 break
            #         if not has_found:
            #             raise RuntimeError(
            #                 "Cannot find the sequence with the same prefix when fixing the logprobs with prefix caching, for sequence index {}.".format(i)
            #             )
            #         else:
            #             logger.warning(
            #                 "Fixed the logprobs affected by prefix caching for sequence index {}.".format(i)
            #             )
            #         outputs[i].prompt_logprobs = logprobs

            flat_index = 0
            for i, doc in enumerate(split):
                outputs_doc = outputs[flat_index : flat_index + len(doc.choices)]
                tokenized_continuations_doc = tokenized_continuations_batch[flat_index : flat_index + len(doc.choices)]
                tokenized_contexts_doc = tokenized_contexts_batch[flat_index : flat_index + len(doc.choices)]
                logprobs_doc = []
                argmax_doc = []
                output_tokens_doc = []
                input_tokens_doc = []

                for output, context, continuation in zip(
                    outputs_doc, tokenized_contexts_doc, tokenized_continuations_doc
                ):
                    continuation_logprobs = []
                    for token, logprobs in zip(continuation[::-1], output.prompt_logprobs[::-1]):
                        if logprobs is None:
                            continue  # skip None entries (prefix caching / chunked prefill artifact)
                        logprob = logprobs[token]
                        assert logprob.logprob <= 0.0, f"Logprob cannot be positive: {logprob.logprob}"
                        continuation_logprobs.append(logprob)

                    bool_score = all(logprob.rank == 1 for logprob in continuation_logprobs)
                    continuation_logprobs = [logprob.logprob for logprob in continuation_logprobs]
                    continuation_logprobs = sum(continuation_logprobs)
                    logprobs_doc.append(continuation_logprobs)
                    argmax_doc.append(bool_score)
                    output_tokens_doc.append(continuation)
                    input_tokens_doc.append(context)

                answer = ModelResponse(
                    input=contexts[i],
                    input_tokens=input_tokens_doc,
                    output_tokens=output_tokens_doc,
                    logprobs=logprobs_doc,
                    argmax_logits_eq_gold=argmax_doc,
                )
                res.append(answer)
                flat_index += len(doc.choices)

        return dataset.get_original_order(res)

    @cached(SamplingMethod.PERPLEXITY)
    def loglikelihood_rolling(self, docs: list[Doc]) -> list[ModelResponse]:
        raise NotImplementedError()


@requires("vllm")
class AsyncVLLMModel(VLLMModel):
    """VLLM models which deploy async natively (no ray). Supports DP and PP/TP but not batch size > 1"""

    DATASET_SPLITS = 1
    is_async = True

    def cleanup(self):
        gc.collect()
        destroy_distributed_environment()
        torch.cuda.empty_cache()

    def _create_auto_model(self, config: VLLMModelConfig):
        """Creates an instance of the async vllm model loaded from HF. Requires using the v1 of VLLM.

        Returns:
            AsyncLLM: The created async VLLM instance
        """
        self.model_args = {
            "model": config.model_name,
            "tokenizer_mode": self._tokenizer_mode,
            "gpu_memory_utilization": config.gpu_memory_utilization,
            "revision": config.revision + (f"/{config.subfolder}" if config.subfolder is not None else ""),
            "dtype": config.dtype,
            "trust_remote_code": config.trust_remote_code,
            "tensor_parallel_size": config.tensor_parallel_size,
            "data_parallel_size": config.data_parallel_size,
            "pipeline_parallel_size": config.pipeline_parallel_size,
            "max_model_len": self._max_length,
            "swap_space": 4,
            "seed": int(config.seed),
            "max_num_seqs": int(config.max_num_seqs),
            "max_num_batched_tokens": int(config.max_num_batched_tokens),
            "enforce_eager": os.environ.get("LIGHTEVAL_ENFORCE_EAGER", "1").strip().lower()
            not in ("0", "false", "no"),
        }
        if os.environ.get("LIGHTEVAL_LIMIT_MM_IMAGE"):
            self.model_args["limit_mm_per_prompt"] = {"image": int(os.environ["LIGHTEVAL_LIMIT_MM_IMAGE"])}
        if os.environ.get("LIGHTEVAL_KV_CACHE_DTYPE"):
            self.model_args["kv_cache_dtype"] = os.environ["LIGHTEVAL_KV_CACHE_DTYPE"]
        if os.environ.get("LIGHTEVAL_MODEL_IMPL"):
            self.model_args["model_impl"] = os.environ["LIGHTEVAL_MODEL_IMPL"]  # "auto"|"vllm"|"transformers"
        _hfo = os.environ.get("LIGHTEVAL_HF_OVERRIDES")
        if _hfo:
            import json as _json

            self.model_args.setdefault("hf_overrides", {}).update(_json.loads(_hfo))
        if config.engine_kwargs:
            self.model_args.update(config.engine_kwargs)

        if config.data_parallel_size > 1:
            self._batch_size = "auto"

        model = AsyncLLM.from_engine_args(AsyncEngineArgs(**self.model_args))

        # If the max_length can't get extracted from the config, it will be inferred from the model
        if self._max_length is None:
            self._max_length = _infer_vllm_max_length(model)

        return model

    async def _async_one_item(
        self,
        index: int,
        doc: Doc,
        generative: bool,
    ) -> Coroutine[None, list, str]:
        """Contains the actual logic of the generation."""
        sampling_params = SamplingParams(**self.config.generation_parameters.to_vllm_dict())

        if not generative:
            sampling_params.temperature = 0
            sampling_params.prompt_logprobs = 1
            sampling_params.max_tokens = 1
            sampling_params.detokenize = False
            prompt = self.prompt_manager.prepare_prompt(doc) + doc.choice
            index_str = f"logprob_{index}"
        else:
            sampling_params.n = doc.num_samples
            if sampling_params.n > 1:
                # Todo clementine: investigate more
                logger.warning(
                    "Careful, there can be unexpected behavior when using sampling evals with the async vllm model"
                )
            sampling_params.max_tokens = self.config.generation_parameters.max_new_tokens or doc.generation_size
            sampling_params.stop = [] if self.use_chat_template else doc.stop_sequences
            sampling_params.logprobs = int(doc.use_logits)
            prompt = self.prompt_manager.prepare_prompt(doc)
            index_str = f"generative_{index}"

        generator = self.model.generate(request_id=index_str, prompt=prompt, sampling_params=sampling_params)
        try:
            while output := await anext(generator):
                continue
        except StopAsyncIteration:
            pass

        return output

    async def _async_batch(self, docs: list[Doc], generative: bool) -> list:
        processed_requests = [
            self._async_one_item(index=index, doc=doc, generative=generative) for index, doc in enumerate(docs)
        ]
        results = await asyncio.gather(*processed_requests)
        return results

    @cached(SamplingMethod.GENERATIVE)
    async def greedy_until(
        self,
        docs: list[Doc],
    ) -> list[ModelResponse]:
        """Generates responses using a greedy decoding strategy until certain ending conditions are met.

        Args:
            docs (list[Doc]): List of documents containing the context for generation.

        Returns:
            list[ModelResponse]: list of generated responses.
        """
        results = []

        responses = await self._async_batch(docs=docs, generative=True)

        for response in responses:
            output_token_ids = [outputs.token_ids for outputs in response.outputs]
            full_logprobs = [output.logprobs for output in response.outputs] or []
            logprobs = [logprob[token_id].logprob for token_id, logprob in zip(output_token_ids[0], full_logprobs[0])]
            result = [output.text for output in response.outputs]
            input_token_ids = response.prompt_token_ids

            cur_response = ModelResponse(
                text=result,
                logprobs=logprobs,
                output_tokens=list(output_token_ids),
                input_tokens=input_token_ids,
            )
            results.append(cur_response)

        return results

    @cached(SamplingMethod.LOGPROBS)
    async def loglikelihood(
        self,
        docs: list[Doc],
    ) -> list[ModelResponse]:
        """Generates responses using a greedy decoding strategy until certain ending conditions are met and
        stores the logprobs.

        Args:
            docs (list[Doc]): List of documents containing the context and choices.

        Returns:
            list[ModelResponse]: list of generated responses.
        """
        results = []

        responses = await self._async_batch(docs=docs, generative=False)

        for response, input in zip(responses, docs):
            continuation_logprobs = []
            for token, logprobs in zip(input.tokenized_continuation[::-1], response.prompt_logprobs[::-1]):
                continuation_logprobs.append(logprobs[token])
            bool_score = all(logprob.rank == 1 for logprob in continuation_logprobs)
            continuation_logprobs = [logprob.logprob for logprob in continuation_logprobs]
            answer = ModelResponse(
                input_tokens=input.tokenized_context + input.tokenized_continuation,
                output_tokens=input.tokenized_continuation,
                logprobs=sum(continuation_logprobs),
                argmax_logits_eq_gold=bool_score,
            )
            results.append(answer)

        return results
