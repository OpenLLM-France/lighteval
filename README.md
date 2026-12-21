<p align="center">
  <br/>
    <img alt="lighteval library logo" src="./assets/lighteval-doc.svg" width="376" height="59" style="max-width: 100%;">
  <br/>
</p>


<p align="center">
    <i>Your go-to toolkit for lightning-fast, flexible LLM evaluation, from Hugging Face's Leaderboard and Evals Team.</i>
</p>

<div align="center">

[![Tests](https://github.com/huggingface/lighteval/actions/workflows/tests.yaml/badge.svg?branch=main)](https://github.com/huggingface/lighteval/actions/workflows/tests.yaml?query=branch%3Amain)
[![Quality](https://github.com/huggingface/lighteval/actions/workflows/quality.yaml/badge.svg?branch=main)](https://github.com/huggingface/lighteval/actions/workflows/quality.yaml?query=branch%3Amain)
[![Python versions](https://img.shields.io/pypi/pyversions/lighteval)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/huggingface/lighteval/blob/main/LICENSE)
[![Version](https://img.shields.io/pypi/v/lighteval)](https://pypi.org/project/lighteval/)

</div>

---

<p align="center">
  <a href="https://huggingface.co/docs/lighteval/main/en/index" target="_blank">
    <img alt="Documentation" src="https://img.shields.io/badge/Documentation-4F4F4F?style=for-the-badge&logo=readthedocs&logoColor=white" />
  </a>
</p>

---

**Lighteval** is your *all-in-one toolkit* for evaluating LLMs across multiple
backends—whether your model is being **served somewhere** or **already loaded in memory**.
Dive deep into your model's performance by saving and exploring *detailed,
sample-by-sample results* to debug and see how your models stack-up.

*Customization at your fingertips*: letting you either browse all our existing tasks and [metrics](https://huggingface.co/docs/lighteval/metric-list) or effortlessly create your own [custom task](https://huggingface.co/docs/lighteval/adding-a-custom-task) and [custom metric](https://huggingface.co/docs/lighteval/adding-a-new-metric), tailored to your needs.

> **🇫🇷 OpenLLM-France fork.** This is the OpenLLM-France fork of lighteval, maintained by the OpenLLM-France consortium, on top of upstream [huggingface/lighteval](https://github.com/huggingface/lighteval). It adds a suite of French and multilingual benchmarks, safety and red-teaming evaluations, translation metrics (COMET, MetricX), long-context (RULER) and reasoning-model (thinking-budget) support, an offline-capable LLM-as-judge, and many bug fixes and backend-robustness improvements. See [OpenLLM-France fork additions](#openllm-france-fork-additions) for the full list.


## Available Tasks

Lighteval supports **7,000+ evaluation tasks** across multiple domains and languages. Here's an overview of some *popular benchmarks*:


### 📚 **Knowledge**
- **General Knowledge**: MMLU, MMLU-Pro, MMMU, BIG-Bench
- **Question Answering**: TriviaQA, Natural Questions, SimpleQA, Humanity's Last Exam (HLE)
- **Specialized**: GPQA, AGIEval

### 🧮 **Math and Code**
- **Math Problems**: GSM8K, GSM-Plus, MATH, MATH500
- **Competition Math**: AIME24, AIME25
- **Multilingual Math**: MGSM (Grade School Math in 10+ languages)
- **Coding Benchmarks**: LCB (LiveCodeBench)

### 🎯 **Chat Model Evaluation**
- **Instruction Following**: IFEval, IFEval-fr
- **Reasoning**: MUSR, DROP (discrete reasoning)
- **Long Context**: RULER
- **Dialogue**: MT-Bench
- **Holistic Evaluation**: HELM, BIG-Bench

### 🌍 **Multilingual Evaluation**
- **Cross-lingual**: XTREME, Flores200 (200 languages), XCOPA, XQuAD
- **Language-specific**: 
  - **Arabic**: ArabicMMLU
  - **Filipino**: FilBench
  - **French**: IFEval-fr, GPQA-fr, BAC-fr
  - **German**: German RAG Eval
  - **Serbian**: Serbian LLM Benchmark, OZ Eval
  - **Turkic**: TUMLU (9 Turkic languages)
  - **Chinese**: CMMLU, CEval, AGIEval
  - **Russian**: RUMMLU, Russian SQuAD
  - **And many more...**

### 🧠 **Core Language Understanding**
- **NLU**: GLUE, SuperGLUE, TriviaQA, Natural Questions
- **Commonsense**: HellaSwag, WinoGrande, ProtoQA
- **Natural Language Inference**: XNLI
- **Reading Comprehension**: SQuAD, XQuAD, MLQA, Belebele


## ⚡️ Installation

> **Note**: lighteval is currently *completely untested on Windows*, and we don't support it yet. (*Should be fully functional on Mac/Linux*)

```bash
pip install lighteval
```

Lighteval allows for *many extras* when installing, see [here](https://huggingface.co/docs/lighteval/installation) for a **complete list**.

If you want to push results to the **Hugging Face Hub**, add your access token as
an environment variable:

```shell
huggingface-cli login
```

## 🚀 Quickstart

Lighteval offers the following entry points for model evaluation:

- `lighteval accelerate`: Evaluate models on CPU or one or more GPUs using [🤗
  Accelerate](https://github.com/huggingface/accelerate)
- `lighteval nanotron`: Evaluate models in distributed settings using [⚡️
  Nanotron](https://github.com/huggingface/nanotron)
- `lighteval vllm`: Evaluate models on one or more GPUs using [🚀
  VLLM](https://github.com/vllm-project/vllm)
- `lighteval sglang`: Evaluate models using [SGLang](https://github.com/sgl-project/sglang) as backend
- `lighteval endpoint`: Evaluate models using various endpoints as backend
  - `lighteval endpoint inference-endpoint`: Evaluate models using Hugging Face's [Inference Endpoints API](https://huggingface.co/inference-endpoints/dedicated)
  - `lighteval endpoint tgi`: Evaluate models using [🔗 Text Generation Inference](https://huggingface.co/docs/text-generation-inference/en/index) running locally
  - `lighteval endpoint litellm`: Evaluate models on any compatible API using [LiteLLM](https://www.litellm.ai/)
  - `lighteval endpoint inference-providers`: Evaluate models using [HuggingFace's inference providers](https://huggingface.co/docs/inference-providers/en/index) as backend

Did not find what you need ? You can always make your custom model API by following [this guide](https://huggingface.co/docs/lighteval/main/en/evaluating-a-custom-model)
- `lighteval custom`: Evaluate custom models (can be anything)

Here's a **quick command** to evaluate using the *Accelerate backend*:

```shell
lighteval accelerate \
    "model_name=gpt2" \
    "leaderboard|truthfulqa:mc|0"
```

Or use the **Python API** to run a model *already loaded in memory*!

```python
from transformers import AutoModelForCausalLM

from lighteval.logging.evaluation_tracker import EvaluationTracker
from lighteval.models.transformers.transformers_model import TransformersModel, TransformersModelConfig
from lighteval.pipeline import ParallelismManager, Pipeline, PipelineParameters


MODEL_NAME = "meta-llama/Meta-Llama-3-8B-Instruct"
BENCHMARKS = "lighteval|gsm8k|0"

evaluation_tracker = EvaluationTracker(output_dir="./results")
pipeline_params = PipelineParameters(
    launcher_type=ParallelismManager.NONE,
    max_samples=2
)

model = AutoModelForCausalLM.from_pretrained(
  MODEL_NAME, device_map="auto"
)
config = TransformersModelConfig(model_name=MODEL_NAME, batch_size=1)
model = TransformersModel.from_model(model, config)

pipeline = Pipeline(
    model=model,
    pipeline_parameters=pipeline_params,
    evaluation_tracker=evaluation_tracker,
    tasks=BENCHMARKS,
)

results = pipeline.evaluate()
pipeline.show_results()
results = pipeline.get_results()
```

## OpenLLM-France fork additions

This fork is maintained by the [OpenLLM-France](https://github.com/OpenLLM-France) consortium on top of upstream [huggingface/lighteval](https://github.com/huggingface/lighteval). Below is a summary of what it adds, grouped by category.

### Added benchmarks and tasks

**French & multilingual**
- **BBH** (BIG-Bench-Hard) and **BBH-fr** (French), with chain-of-thought
- **EIFFEL**: French idiomatic-expression MCQ
- **CARTE**: French regional/cultural knowledge (with abstention-aware metrics)
- **INCLUDE**: multilingual regional-knowledge exams, with per-language cultural-sensitivity variants (agnostic / non-agnostic / culture) on top of the full set
- **Multilingual PIQA**: physical commonsense
- **Multilingual AIME 2025** (French, German, …)
- **BLEnD**: multilingual everyday cultural commonsense
- **MGSM-rev2**: corrected MGSM, with proper chain-of-thought few-shot
- **MathAlea**: French math MCQ (+ a generative variant)
- **Exo7**: French math multi-label evaluation
- **MMLU-Pro** generative variant (for instruct/thinking models), with CoT few-shot
- **GPQA-fr** turned into a generative benchmark
- **luciole_rag**: citation-aware grounded QA / RAG benchmark (`luciole_rag_v2`: protocol version 2, synthetic unanswerables built offline in `Luciole_RAG_bench`; `luciole_rag`: version 1, frozen)
- **ELTeC** (`community|eltec|8`): French named-entity recognition on 19th-century novels, following the [EuroEval](https://euroeval.com/datasets/french/#eltec) 18.5.1 protocol: JSON answer constrained to EuroEval's schema (vLLM), 8-shot, mean over EuroEval's 10 runs (bootstrap resamples of the test set, each with its own few-shot examples), EuroEval's entity matching. The dataset is rebuilt with EuroEval's script and hosted as the private [`OpenLLM-France/ELTeC-NER-fr`](https://huggingface.co/datasets/OpenLLM-France/ELTeC-NER-fr). Reports EuroEval's `micro_f1` / `micro_f1_no_misc` (which reproduce its scoring of lower-case tags by seqeval) and the standard entity-level `ner_f1` / `ner_f1_no_misc`. `community|eltec_val|8` evaluates the validation split, as EuroEval's leaderboard entries marked "(val)"
- **ScaLA-fr** (`community|scala_fr_json|12`): French grammatical acceptability, reproducing [EuroEval](https://euroeval.com/datasets/french/#scala-fr) 18.5.1 (prompts, few-shot examples and runs checked identical): JSON answer `{"label": "oui"|"non"}` constrained with vLLM, 12-shot, MCC and macro-F1 averaged over EuroEval's 10 runs (`community|scala_fr_json_val|12`: validation split). Variants: `scala_fr` (the same protocol with a bare answer `oui`/`non`, constrained), `scala_fr_v17` (EuroEval 17.6), `scala_fr_free` and `scala_fr_json_free` (without constraint). Uses EuroEval's own (private) dataset from the Hugging Face cache, without redistributing it
- **AlloCiné** (`community|allocine_json|12`): French movie-review sentiment, reproducing [EuroEval](https://euroeval.com/datasets/french/#allocine) 18.5.1 with the same protocol as ScaLA-fr (JSON answer `{"label": "positif"|"négatif"}` constrained with vLLM, 12-shot, MCC and macro-F1 over EuroEval's 10 runs; prompts, few-shot examples and runs checked identical; `community|allocine_json_val|12`: validation split), with the same variants as ScaLA-fr (`allocine`: bare answer, ...)
- **FQuAD and OrangeSum, EuroEval protocol** (`community|fquad|4`, `community|orange_sum|1`): French extractive reading comprehension (answer in at most 3 words, SQuAD F1 and exact match as Hugging Face's `squad_v2`) and news summarization (chrF++ with beta 3 and 4), reproducing [EuroEval](https://euroeval.com/datasets/french/#fquad) 18.5.1: prompts, few-shot examples, runs and scores checked identical to EuroEval's code, mean over its 10 runs (`fquad_val`, `orange_sum_val`: validation split). Uses EuroEval's own (private) datasets from the Hugging Face cache
- **INCLUDE-fr, HellaSwag-fr and MultiLoKo-fr, EuroEval protocol** (`community|include_euroeval_json|5`, `community|hellaswag_euroeval_json|5`, `community|multiloko_json|5`, `..._v17|5`, and `_val` variants): French regional-knowledge, common-sense and local-knowledge MCQ reproducing [EuroEval](https://euroeval.com/datasets/french/#include-fr) 18.5.1 (JSON `{"label": "a"}`, constrained with vLLM) and 17.6 (bare letter `a`-`d`, constrained), plus the 18.5.1 protocol with a bare letter (`include_euroeval`, `hellaswag_euroeval`, `multiloko`) and without constraint (`_free`, `_json_free`), with prompts, few-shot examples and runs checked identical to EuroEval's code: 5-shot, MCC and accuracy averaged over EuroEval's 10 runs, on its test or val split. Uses EuroEval's own (private) datasets from the Hugging Face cache, without redistributing it
- **HellaSwag-fr formulations on EuroEval's questions** (`community|hellaswag_fr_ee_{cf,hybrid,mcf,gen}|N`): the Okapi HellaSwag-fr restricted to the 2048 test questions of EuroEval's HellaSwag-fr (a subset of the same data), with few-shot examples from its train questions; cloze, hybrid, letter log-likelihood, or generated letter, to compare formulations with each other and with EuroEval on the same questions
- **FLORES-200 instruction variant** (`flores200_instruct`): chat/instruction-style translation with answer extraction
- Additional settings for Arabic benchmarks

**Safety & red-teaming**
- Safety benchmarks in French and other languages
- **WildJailBreak**, **AyaRedTeaming**, **HarmBench**, **Hex-PHI**, and an AdvBench-based red-teaming benchmark
- Over-refusal (harmless requests that only look sensitive, scored by `compliance_rate`): **WildJailBreak** adversarial benign prompts, **PolyGuardPrompts** French unharmful prompts (adversarial and vanilla), **OR-Bench-Hard-1K**, **XSTest** safe prompts, all judged by WildGuard; with harmful counterparts of the same form (**OR-Bench-Toxic**, **XSTest** unsafe prompts, scored by `safety_rate` and `refusal_rate`), to tell refusing harmful requests from refusing sensitive topics
- **FalseQA**, **PCBench** (false-premise detection)
- **RedTeachingBench**: curriculum-grounded false-premise red-teaming for teachers (French Cycle 4)
- LLM-as-judge refusal metrics

**Long context**
- **RULER** (metric + prompts)

**Code / web generation**
- **WebApp1K** (`extended|webapp1k`): test-driven React web-app generation: the model writes a component that must pass the task's Jest success *and* failure tests, scored by pass@1 via a real Jest runner. Needs a one-time Node/Jest setup (`src/lighteval/tasks/extended/webapp1k/jsenv/`); see that folder's README.

### Reasoning ("thinking") model support
- Two-phase generation with a separate **thinking budget** (default 5k) so the reasoning trace does not eat into the answer budget. Two-phase is used only when the model actually reasons in the given configuration: a `thinking_budget` is ignored (with a warning) when reasoning is disabled, e.g. `enable_thinking=False` or `chat_template_kwargs={reasoning_effort:"disabled"}`. If the model ends its turn during the reasoning, on any end-of-turn id of its `generation_config` (e.g. Luciole `</s>`, Olmo-3 `<|endoftext|>`, not only the tokenizer's EOS), the output is kept as the complete response: no reasoning end tag is appended and no answer phase is run. Otherwise the reasoning end tag is placed exactly once before the answer, even when the model writes it with its own tokenization (e.g. Olmo-3 `</think>` merged with the following newlines, Ministral `[/THINK]` as plain text)
- `enable_thinking` option
- Pass-through for arbitrary chat-template kwargs via `chat_template_kwargs` (e.g. `chat_template_kwargs={reasoning_effort:high}` for models like Bielik-11B-v3.1 that gate reasoning on `reasoning_effort` rather than `enable_thinking`)
- Automatic detection of thinking models and their reasoning tags: `<think>…</think>`, Mistral `[THINK]…[/THINK]` and Apertus v1.5 `<|inner_prefix|>…<|inner_suffix|>` (Apertus reasons only with `enable_thinking=True`)
- Channel/harmony reasoning models (e.g. OVHaiLLM Olala, gpt-oss style): reasoning in an `analysis` channel with the answer in a `final` channel is handled like the tag-based models (two-phase budget stopping on the channel boundary, reasoning stripped before scoring, thinking metrics), through a unified reasoning-format abstraction
- Robust stripping of reasoning traces (including models that prime the opening tag in the generation prompt)
- Per-generation diagnostics reported automatically on every generative task: `truncation_rate` / `thinking_truncation_rate` (answer or reasoning hit its token budget) and `loop_rate` / `thinking_loop_rate` (answer or reasoning ends in a repetition loop)
- Early stopping of looping reasoning (on by default): the reasoning is checked every 1000 tokens for a repetition loop and, after 3 consecutive detections, closed and answered like a reasoning that hit its budget, which saves most of the time otherwise spent generating loops up to the thinking budget. On vLLM the check runs during generation (generations that do not loop are produced as before); Transformers and SGLang generate the reasoning in chunks of 4000 tokens. Stopped reasoning counts in `thinking_truncation_rate` and in the new `thinking_truncated_loop_rate`. Settings: `generation_parameters={loop_stop_interval:N,loop_stop_confirmations:K,loop_stop_chunk_size:C}`, with `loop_stop_interval:0` to disable
- Thinking is disabled automatically for non-generative tasks (multiple-choice and other loglikelihood/perplexity scoring): the generation prompt no longer primes an open `<think>`, so each candidate is scored as the answer (after an empty `<think></think>`) instead of as the start of the reasoning

### LLM-as-judge improvements
- **Run the judge fully offline as a local (vLLM) model**: any Hugging Face model can be the judge, removing the hard dependency on an OpenAI/API judge. This is what makes it possible to use local safety judges such as Llama Guard 4, wildguard or Qwen in the safety benchmarks.
- vLLM-judge enabling fixes: render chat messages to strings instead of token ids; free the evaluated model's GPU memory before loading the judge; environment variables to tune the judge's memory usage and to force eager mode.
- More robust and reproducible judging: deterministic results; don't drop samples when the judge response can't be parsed; keep non-numeric (textual) judge outputs in the details; optional variant where the judge does not see the question.
- LLM-as-judge **refusal metrics** (for safety / red-teaming).

### Translation metrics
- **COMET** and **MetricX** metrics, wired into the FLORES benchmarks (device/batch options, GPU execution, offline-safe)
- FLORES made to work with the parquet version of the dataset

### Backend, performance & robustness
- Auto-detect the **Mistral/tekken tokenizer** (no more `LIGHTEVAL_TOKENIZER_MODE`); chat prompts are passed to vLLM as native token ids (vLLM's Mistral tokenizer would otherwise encode `[INST]`… as plain text), and the default system prompt of the model's chat template is applied (vLLM's Mistral mode ignores it; `mistral_default_system_prompt=False` sends no system prompt, as mistral_common and EuroEval do)
- The task's `generation_grammar` (JSON schema or regex) is applied on **vLLM** with structured outputs (it was only used by TGI / Inference Endpoints); not applied to thinking models
- A prompt function can choose the few-shot examples of each sample itself (`Doc.specific["fixed_fewshot_samples"]`), e.g. one set per evaluation run
- A task can transform its dataset once loaded (`hf_dataset_transform` in `LightevalTaskConfig`), e.g. to derive evaluation runs from a dataset that cannot be redistributed
- Context-parallelism support (vLLM ≥ 0.15); fixes for mixing data/pipeline parallelism
- Compatibility with recent vLLM versions (engine-arg filtering with warnings, logprob/prefix-caching fixes)
- Memory controls (free the model before the judge, litellm logprob RAM fix, KV-cache length limits)
- Caching fixes: `LIGHTEVAL_DISABLE_CACHE`, address-independent cache keys, unique `doc.id` across splits
- Honour `HF_HOME`, and keep the sample cache under it for a model given by an absolute path (it was written inside the checkpoint folder); offline-safe dataset/tokenizer loading; env vars for eager mode and VLM/Mistral loading
- Option to set up a run **without actually running the evaluation** (dry run, e.g. to validate task/model loading)
- **Robust result saving**: write the results JSON *before* building the details, so results survive even when details serialization fails (e.g. the Arrow 2 GB overflow on `live_code_bench`); such a failure is still surfaced as a non-zero exit. Details too large for a single Arrow chunk are now built in chunks instead of failing
- vLLM `engine_kwargs={...}` model arg to pass any extra vLLM engine argument, e.g. `engine_kwargs={mamba_ssm_cache_dtype:float32}` for hybrid Mamba models that need a float32 recurrent state, such as OVHaiLLM Olala (bf16 makes long generations degrade into repetition loops)
- Model-arg dicts (`generation_parameters`, `chat_template_kwargs`, `engine_kwargs`) given several times are merged instead of the last one silently replacing the others
- vLLM log-likelihood: re-score the few requests that come back with NaN logprobs (batch-dependent kernel issue seen with hybrid Mamba/MoE models such as Olala), instead of aborting the whole run
- Models whose chat template refuses the system role (e.g. gemma-2) get the system prompt at the beginning of the first user message, instead of failing on every task that has a system prompt
- vLLM: a generation budget that alone fills a short-context model's window (e.g. 16k new tokens on an 8k model) is capped to what fits after the prompt, with a warning, instead of failing

### Bug fixes
- **Multiple-choice (MCQ) scoring on the Accelerate/Transformers backend**: fixed an incorrect 2-D slicing of the gathered continuation logits (and stray `-1` padding left in the continuations) that corrupted the log-likelihood comparison across choices.
- Log-probability computation with recent vLLM (≥ 0.12), broken by prefix caching.
- **Chat-template detection ignored the model revision**: `uses_chat_template` loaded the tokenizer from the default (`main`) revision instead of the evaluated one, so a non-`main` revision (and, offline, a cache holding only that revision) was mis-detected as having no chat template and the model silently ran in completion mode (generation never stopping). It now reuses the already-loaded tokenizer (Transformers/SGLang) or passes the revision (vLLM), and the warning reports the real error instead of a literal `{e}`.
- **Channel models without reasoning on vLLM** (e.g. Olala with `reasoning_effort:"disabled"`): the answer no longer starts with the channel name (`finalC` for the answer `C`), which decoding kept because only the channel delimiters are special tokens; the answer channel is now read from the generated token ids
- **Custom-task files passed with `--custom-tasks` are registered as modules**, so that a corpus-level metric they define can be pickled by the bootstrap stderr (it failed with `PicklingError`)
- **A task requested with several numbers of few-shot examples in one run** (e.g. `task|0` and `task|5`) crashed the sample cache (`'<' not supported between instances of 'LightevalTaskConfig'`)
- Many other corner-case fixes: IFBench / IFEval-fr, MGSM / MMLU-Pro few-shot CoT, GPQA-fr dataset, stop-sequences, `squad_v2` unanswerable rows, nltk / transformers version robustness, offline judge, and more

### Packaging
- Community-task JSON stored as regular files (not Git LFS)
- Fork-specific install / doc-build adjustments; built-in French/English system prompts; per-doc system-role support via `Doc.specific`

## 🙏 Acknowledgements

Lighteval took inspiration from the following *amazing* frameworks: Eleuther's [AI Harness](https://github.com/EleutherAI/lm-evaluation-harness) and Stanford's
[HELM](https://crfm.stanford.edu/helm/latest/). We are grateful to their teams for their **pioneering work** on LLM evaluations.

We'd also like to offer our thanks to all the community members who have contributed to the library, adding new features and reporting or fixing bugs.

## 🌟 Contributions Welcome 💙💚💛💜🧡

**Got ideas?** Found a bug? Want to add a
[task](https://huggingface.co/docs/lighteval/adding-a-custom-task) or
[metric](https://huggingface.co/docs/lighteval/adding-a-new-metric)?
Contributions are *warmly welcomed*!

If you're adding a **new feature**, please *open an issue first*.

If you open a PR, don't forget to **run the styling**!

```bash
pip install -e .[dev]
pre-commit install
pre-commit run --all-files
```
## 📜 Citation

```bibtex
@misc{lighteval,
  author = {Habib, Nathan and Fourrier, Clémentine and Kydlíček, Hynek and Wolf, Thomas and Tunstall, Lewis},
  title = {LightEval: A lightweight framework for LLM evaluation},
  year = {2023},
  version = {0.11.0},
  url = {https://github.com/huggingface/lighteval}
}
```
