# MIT License

# Copyright (c) 2026 OpenLLM-France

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
"""
name:
INCLUDE-fr and HellaSwag-fr (French multiple-choice, EuroEval protocol)

dataset:
EuroEval/include-fr-mini, EuroEval/hellaswag-fr-mini

abstract:
EuroEval's French INCLUDE: 4-option multiple-choice questions from French exams, taken from
`CohereLabs/include-base-44` (French): its validation split gives EuroEval's train split (22
questions), and its test split EuroEval's val (64) and test (318) splits, after removing questions
shorter than 30 characters. EuroEval's French HellaSwag: 4 endings of a situation, from the Okapi
translation of HellaSwag (`jon-tow/okapi_hellaswag`, French validation split), with 1024 train, 256
val and 2048 test questions. The model answers with the letter of the option.

languages:
french

tags:
knowledge, common-sense, multiple-choice, french

paper:
https://euroeval.com/datasets/french/#include-fr
https://euroeval.com/datasets/french/#hellaswag-fr

--------------------------------------------------------------------------------------------------
How to run (5-shot, as in EuroEval)::

    lighteval vllm "model_name=..." "community|include_euroeval_fr_v17|5" --custom-tasks community_tasks/include_euroeval.py

Tasks, for the two datasets (``include_euroeval_fr``, ``hellaswag_euroeval_fr``), the two versions of
EuroEval's protocol and the two evaluated splits (with the INCLUDE-fr names):
  * ``include_euroeval_fr_v17``: EuroEval 17.6 (the version of Luciole's leaderboard entries), the
    answer is a bare letter, "a", "b", "c" or "d";
  * ``include_euroeval_fr_v18``: EuroEval 18.5.1 (from 18.3), the answer is JSON, {"label": "a"};
  * with ``_val``: the val split (INCLUDE-fr: 64 questions, HellaSwag-fr: 256), which EuroEval
    evaluates for the leaderboard entries marked "(val)", such as Luciole's; otherwise the test split
    (INCLUDE-fr: 318 questions, HellaSwag-fr: 2048).

Data: EuroEval's own datasets, at the revisions pinned by EuroEval (from 18.4), which are private on the
Hugging Face Hub but readable with the token that the `euroeval` package uses. It is not
redistributed: download it once into the Hugging Face cache (e.g. with
`datasets.load_dataset(repo, revision=revision, token=...)`, see `DATASETS`), then run offline. The evaluation
runs are derived from it when the task is loaded (`hf_dataset_transform`).

Protocol (EuroEval knowledge and common-sense tasks, French prompt, as for instruction-tuned models):
  * 10 evaluation runs, as EuroEval's iterations: each run scores a bootstrap resample of the
    evaluated split, with its own 5 few-shot examples drawn from a resample of the train split
    (one per label in turn, a, b, c, d, then shuffled). The resamples reproduce EuroEval's
    `load_data` and `extract_few_shot_examples` (seed 4242) of each version. The scores are the mean
    over the runs, and `<metric>_stderr` the standard error over the runs (EuroEval displays 1.96
    times this standard error).
  * The question and its options are written on one line ("... Choix: a. ... b. ..."), followed by
    the instruction « Répondez à la question ci-dessus par 'a', 'b', 'c' ou 'd', et rien d'autre. »
    (17.6), or with the JSON answers in place of the letters (18.5.1). Each few-shot example is a user
    turn followed by an assistant turn with the gold answer.
  * Generation: constrained by vLLM's structured outputs to the letters (17.6, at most 10 new tokens)
    or to the JSON schema `{"label": "a" | "b" | "c" | "d"}` (18.5.1, at most 50 new tokens). The
    generation of reasoning ("thinking") models is not constrained, as in EuroEval; other backends
    ignore the constraint.
  * Prediction: the generated letter (17.6), or the label of the last JSON object with a string
    "label" (18.5.1); otherwise the content of a `\\boxed{}`, a candidate label the answer starts
    with, or the closest candidate by EuroEval's weighted edit distance. EuroEval reads the label from
    the top-20 logprobs when it can; with the constrained generation (and vLLM listing the sampled
    token first) this is the generated label.
  * Metrics, per run: `mcc` (Matthews correlation coefficient, EuroEval's main score) and `accuracy`.

Differences with EuroEval:
  * Generation parameters come from the lighteval model arguments; EuroEval uses greedy decoding
    unless the model's generation config sets the temperature, top-p, top-k or repetition penalty
    (it then samples, with seed 4242).
  * Reasoning models: EuroEval allows 8192 new tokens in all; here the reasoning has its own budget
    (`thinking_budget`).
  * Base (non-chat) models get EuroEval's instruction prompt as plain text, not its base-model prompt.
"""

import ast
import json
import random
import re
from collections import Counter

import numpy as np
from datasets import Dataset, DatasetDict

from lighteval.metrics.metrics_sample import SampleLevelComputation
from lighteval.metrics.utils.metric_utils import CorpusLevelMetricGrouping
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc, SamplingMethod


HF_REPO = "EuroEval/include-fr-mini"
HF_REVISION = "ed08b6d79135dba0956d344997779d844922819f"
# EuroEval's multiple-choice datasets evaluated with this protocol: task prefix -> (repository, revision).
# HellaSwag-fr is EuroEval's common-sense task, with the same prompt, labels and few-shot examples as
# its knowledge task (INCLUDE-fr).
DATASETS = {
    "include_euroeval_fr": (HF_REPO, HF_REVISION),
    "hellaswag_euroeval_fr": ("EuroEval/hellaswag-fr-mini", "22ce3fbeaebca06f2eec93ebec0cb5f3b56dd79b"),
}

SEED = 4242
NUM_ITERATIONS = 10
NUM_FEW_SHOT = 5
LABELS = ["a", "b", "c", "d"]
OUTPUT_KEY = "label"
VERSIONS = ("v17", "v18")
# At most this many new tokens, per version (EuroEval's `max_generated_tokens`).
GENERATION_SIZE = {"v17": 10, "v18": 50}

INSTRUCTION_TEMPLATE = "Question: {text}\n\nRépondez à la question ci-dessus par {labels_str}, et rien d'autre."

# EuroEval's structured-output constraints: the letters (17.6), the JSON schema (18.5.1).
GRAMMARS = {
    "v17": {"type": "regex", "value": "(" + "|".join(LABELS) + ")"},
    "v18": {
        "type": "json",
        "value": {
            "type": "object",
            "properties": {OUTPUT_KEY: {"type": "string", "enum": LABELS}},
            "required": [OUTPUT_KEY],
            "additionalProperties": False,
        },
    },
}

_JSON_DICT_RE = re.compile(r"\{[^{}]*?\}", flags=re.DOTALL)
_BOXED_RE = re.compile(r"boxed\{(.*?)\}")


# --------------------------------------------------------------------------------------------------
# Evaluation runs (EuroEval's bootstrap and few-shot selection)
# --------------------------------------------------------------------------------------------------


def _shuffled(rows: list[dict], seed: int) -> list[dict]:
    """`datasets.Dataset.shuffle(seed=seed)`: a permutation drawn by `np.random.default_rng(seed)`."""
    return [rows[idx] for idx in np.random.default_rng(seed).permutation(len(rows))]


def extract_few_shot_examples(train: list[dict], iteration: int, version: str) -> list[dict]:
    """The few-shot examples of an evaluation run, as EuroEval's `extract_few_shot_examples`.

    `train` is the run's bootstrap resample of the train split. In 18.5.1 the examples are drawn
    from the short ones (shuffled again); in 17.6 the short ones are counted but not used.
    """
    seed = SEED + iteration
    pool = _shuffled(train, seed)
    for max_num_chars in [512, 1024, 2048, 4096, 8192]:
        short = [row for row in pool if len(row["text"]) < max_num_chars]
        if len(short) >= NUM_FEW_SHOT:
            break
    else:
        raise ValueError("Could not find enough short examples for few-shot learning.")
    if version == "v18":
        pool = _shuffled(short, seed)
    examples: list[dict] = []
    label_idx = 0
    labels_with_no_samples: set[str] = set()
    while len(examples) < NUM_FEW_SHOT and pool:
        if len(labels_with_no_samples) == len(LABELS):
            raise ValueError("Could not find enough examples of each label for few-shot learning.")
        label = LABELS[label_idx % len(LABELS)]
        label_idx += 1
        candidates = [row for row in pool if str(row["label"]).lower() == label]
        if not candidates:
            labels_with_no_samples.add(label)
            continue
        example = candidates[0]
        examples.append(example)
        pool = [row for row in pool if row["text"] != example["text"]]
    # EuroEval: random.seed(seed); random.shuffle(examples)
    random.Random(seed).shuffle(examples)
    return examples


def euroeval_iterations(dataset: DatasetDict, version: str, split: str) -> DatasetDict:
    """EuroEval's 10 evaluation runs of the `split` split ("test" or "val"), with their few-shot examples.

    Reproduces `euroeval.data_loading.load_data`: the evaluated split replaces the test split, then
    the train, val and test splits are bootstrapped in this order with `np.random.default_rng(4242)`.
    Returns a dataset with a single `test` split, one row per distinct question of each run:
    `iteration`, `index` (row in the evaluated split), `count` (number of draws), `text`, `label`,
    `fewshot_texts` and `fewshot_labels`.
    """
    splits = {
        name: [dict(row, index=idx) for idx, row in enumerate(dataset[name])] for name in ("train", "val", "test")
    }
    splits["test"] = splits[split]
    # EuroEval removes the examples with an empty text (from all splits, before bootstrapping).
    splits = {name: [row for row in rows if len(row["text"]) > 0] for name, rows in splits.items()}
    rng = np.random.default_rng(seed=SEED)
    bootstrap = {name: rng.integers(0, len(rows), size=(NUM_ITERATIONS, len(rows))) for name, rows in splits.items()}
    columns: dict[str, list] = {
        key: [] for key in ("iteration", "index", "count", "text", "label", "fewshot_texts", "fewshot_labels")
    }
    for iteration in range(NUM_ITERATIONS):
        train = [splits["train"][idx] for idx in bootstrap["train"][iteration]]
        few_shots = extract_few_shot_examples(train, iteration, version)
        for position, count in sorted(Counter(bootstrap["test"][iteration].tolist()).items()):
            row = splits["test"][position]
            columns["iteration"].append(iteration)
            columns["index"].append(row["index"])
            columns["count"].append(count)
            columns["text"].append(row["text"])
            columns["label"].append(row["label"])
            columns["fewshot_texts"].append([example["text"] for example in few_shots])
            columns["fewshot_labels"].append([example["label"] for example in few_shots])
    return DatasetDict({"test": Dataset.from_dict(columns)})


# --------------------------------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------------------------------


def answer(label: str, version: str) -> str:
    """The gold answer of a question: the letter (17.6), or EuroEval's JSON (18.5.1)."""
    return label if version == "v17" else json.dumps({OUTPUT_KEY: label}, ensure_ascii=False)


def question_labels(text: str) -> list[str]:
    """The labels of the options of a question ("a. ", "b. ", ...), as EuroEval lists them."""
    return [label for label in LABELS if re.search(rf"\b{label}\. ", text)] or LABELS


def labels_str(labels: list[str], version: str) -> str:
    """`'a', 'b', 'c' ou 'd'` (17.6), or the JSON answers joined the same way (18.5.1)."""
    forms = [f"'{label}'" if version == "v17" else answer(label, version) for label in labels]
    return forms[0] if len(forms) == 1 else ", ".join(forms[:-1]) + " ou " + forms[-1]


def _question_doc(text: str, label: str, version: str, task_name: str | None) -> Doc:
    text = text.replace("\n", " ").strip()
    labels = question_labels(text)
    return Doc(
        task_name=task_name,
        query=INSTRUCTION_TEMPLATE.format(text=text, labels_str=labels_str(labels, version)),
        choices=[answer(label, version)],
        gold_index=0,
        specific={"label": label, "labels": labels},
    )


def include_euroeval_prompt(line: dict, task_name: str | None = None, version: str = "v17") -> Doc:
    """A question of one evaluation run, with the run's few-shot examples."""
    doc = _question_doc(line["text"], line["label"], version, task_name)
    doc.specific.update(
        iteration=line["iteration"],
        index=line["index"],
        count=line["count"],
        fixed_fewshot_samples=True,
    )
    doc.fewshot_samples = [
        _question_doc(text, label, version, task_name)
        for text, label in zip(line["fewshot_texts"], line["fewshot_labels"])
    ]
    return doc


# --------------------------------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------------------------------


def extract_json_label(text: str) -> str | None:
    """The stripped string "label" of the last JSON object of `text` that has one (EuroEval's rule)."""
    for match in reversed(list(_JSON_DICT_RE.finditer(text))):
        for parse in (json.loads, ast.literal_eval):
            try:
                value = parse(match.group())
            except Exception:
                continue
            if isinstance(value, dict) and isinstance(value.get(OUTPUT_KEY), str):
                return value[OUTPUT_KEY].strip()
            break
    return None


def weighted_edit_distance(source: str, target: str, insertion: int, deletion: int, substitution: int) -> int:
    """Weighted Levenshtein distance from `source` to `target` (as `Levenshtein.distance(..., weights=...)`)."""
    previous = [j * insertion for j in range(len(target) + 1)]
    for i, source_char in enumerate(source, start=1):
        current = [i * deletion]
        for j, target_char in enumerate(target, start=1):
            current.append(
                min(
                    previous[j] + deletion,
                    current[j - 1] + insertion,
                    previous[j - 1] + (0 if source_char == target_char else substitution),
                )
            )
        previous = current
    return previous[-1]


def predict_label(generation: str, candidates: list[str], version: str) -> str:
    """The predicted label, as EuroEval's `extract_labels_from_generation` (text fallback of the logprobs)."""
    prediction = generation.strip()
    if version == "v18" and (json_label := extract_json_label(prediction)) is not None:
        prediction = json_label
    if (boxed := _BOXED_RE.search(prediction)) is not None:
        prediction = boxed.group(1)
    prefixed = [candidate for candidate in candidates if prediction.lower().startswith(candidate)]
    if prefixed:
        return prefixed[0]
    # Insertions and substitutions are heavily penalised: the label must be in the answer.
    distances = {
        candidate: weighted_edit_distance(prediction.lower(), candidate, insertion=1000, deletion=1, substitution=1000)
        for candidate in candidates
    }
    return min(distances, key=lambda candidate: distances[candidate])


# --------------------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------------------


def matthews_corrcoef(golds: list[str], preds: list[str]) -> float:
    """Matthews correlation coefficient (`sklearn.metrics.matthews_corrcoef`, 0 when undefined)."""
    labels = sorted(set(golds) | set(preds))
    index = {label: idx for idx, label in enumerate(labels)}
    confusion = np.zeros((len(labels), len(labels)), dtype=np.float64)
    for gold, pred in zip(golds, preds):
        confusion[index[gold], index[pred]] += 1
    true_counts, pred_counts = confusion.sum(axis=1), confusion.sum(axis=0)
    n_correct, n_samples = np.trace(confusion), confusion.sum()
    cov_ytyp = n_correct * n_samples - np.dot(true_counts, pred_counts)
    cov_ypyp = n_samples**2 - np.dot(pred_counts, pred_counts)
    cov_ytyt = n_samples**2 - np.dot(true_counts, true_counts)
    if cov_ypyp * cov_ytyt == 0:
        return 0.0
    return float(cov_ytyp / np.sqrt(cov_ytyt * cov_ypyp))


def accuracy(golds: list[str], preds: list[str]) -> float:
    return sum(gold == pred for gold, pred in zip(golds, preds)) / len(golds)


class IncludePreparator(SampleLevelComputation):
    """Per sample: the gold and predicted labels, with the sample's run and number of draws."""

    def __init__(self, version: str):
        self.version = version

    def compute(self, doc: Doc, model_response, **kwargs) -> dict:
        texts = getattr(model_response, "final_text", None) or getattr(model_response, "text", None) or [""]
        item = {
            "gold": doc.specific["label"],
            "pred": predict_label(texts[0], doc.specific["labels"], self.version),
            "iteration": doc.specific["iteration"],
            "count": doc.specific["count"],
        }
        return {"mcc": item, "accuracy": item}


class IterationsScore:
    """Mean and standard error over the evaluation runs of a corpus-level score (as EuroEval's scores).

    Each run's score is computed on its bootstrap resample: every question counted as many times as
    it was drawn. Returns a dict, so lighteval reports `<name>_stderr` as is, without bootstrapping it.
    """

    def __init__(self, name: str, score_fn):
        self.name = name
        self.score_fn = score_fn
        self.__name__ = f"{name}_over_iterations"

    def __call__(self, items: list[dict]) -> dict[str, float]:
        runs: dict[int, tuple[list[str], list[str]]] = {}
        for item in items:
            golds, preds = runs.setdefault(item["iteration"], ([], []))
            golds.extend([item["gold"]] * item["count"])
            preds.extend([item["pred"]] * item["count"])
        scores = [self.score_fn(*runs[iteration]) for iteration in sorted(runs)]
        mean = sum(scores) / len(scores)
        if len(scores) > 1:
            variance = sum((score - mean) ** 2 for score in scores) / (len(scores) - 1)
            stderr = (variance / len(scores)) ** 0.5
        else:
            stderr = float("nan")
        return {self.name: mean, f"{self.name}_stderr": stderr}


CORPUS_FUNCTIONS = {
    "mcc": IterationsScore("mcc", matthews_corrcoef),
    "accuracy": IterationsScore("accuracy", accuracy),
}


def _metrics(version: str) -> CorpusLevelMetricGrouping:
    return CorpusLevelMetricGrouping(
        metric_name=list(CORPUS_FUNCTIONS),
        higher_is_better=dict.fromkeys(CORPUS_FUNCTIONS, True),
        category=SamplingMethod.GENERATIVE,
        sample_level_fn=IncludePreparator(version),
        corpus_level_fn=CORPUS_FUNCTIONS,
    )


def _task(prefix: str, version: str, split: str) -> LightevalTaskConfig:
    def prompt_fn(line: dict, task_name: str | None = None) -> Doc:
        return include_euroeval_prompt(line, task_name, version=version)

    def dataset_transform(dataset: DatasetDict) -> DatasetDict:
        return euroeval_iterations(dataset, version=version, split=split)

    return LightevalTaskConfig(
        name=f"{prefix}_{version}" + ("_val" if split == "val" else ""),
        suite=["community"],
        prompt_function=prompt_fn,
        hf_repo=DATASETS[prefix][0],
        hf_revision=DATASETS[prefix][1],
        hf_subset="default",
        hf_dataset_transform=dataset_transform,
        hf_avail_splits=["test"],
        evaluation_splits=["test"],
        few_shots_split=None,
        few_shots_select=None,
        generation_size=GENERATION_SIZE[version],
        generation_grammar=GRAMMARS[version],
        metrics=[_metrics(version)],
        version=0,
    )


TASKS_TABLE = [
    _task(prefix, version, split) for prefix in DATASETS for version in VERSIONS for split in ("test", "val")
]
