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
ScaLA-fr and AlloCiné (French label classification, EuroEval protocol)

dataset:
EuroEval/scala-fr, EuroEval/allocine-mini

abstract:
Two EuroEval tasks where the model answers with a label, as JSON.
ScaLA-fr (linguistic acceptability): the model tells whether a French sentence is grammatically
correct. EuroEval takes sentences of the Universal Dependencies French-GSD treebank (CC BY-SA 4.0)
and makes half of them incorrect by deleting a word or swapping two neighbouring words (avoiding
changes that usually keep the sentence correct, using the part-of-speech tags). Note that the
sentences are joined from the treebank tokens, so that elisions keep a space ("l' après-midi").
AlloCiné (sentiment classification): the model tells whether a review of the French movie website
AlloCiné is positive or negative (EuroEval keeps reviews rated at most 2 or at least 4 out of 5, from
the dataset of https://github.com/TheophileBlard/french-sentiment-analysis-with-bert), with 1024 train,
256 val and 2048 test reviews.

languages:
french

tags:
linguistic-acceptability, grammar, sentiment, french

paper:
https://euroeval.com/datasets/french/#scala-fr
https://euroeval.com/datasets/french/#allocine

--------------------------------------------------------------------------------------------------
How to run (12-shot, as in EuroEval)::

    lighteval vllm "model_name=..." "community|scala_fr_v18_json|12" --custom-tasks community_tasks/scala_fr.py
    lighteval vllm "model_name=..." "community|allocine_v18_json|12" --custom-tasks community_tasks/scala_fr.py

Tasks, for the two datasets (``scala_fr``, ``allocine``), in five variants: the two versions of
EuroEval's protocol as they are, and the 18.5.1 protocol with the other answer format or without
constrained generation (to measure the effect of the answer format). The version (``v17`` or ``v18``)
sets the few-shot selection and the answer budget; the format (``bare`` or ``json``) the instruction,
the answers of the few-shot examples and the prediction; ``_free`` drops the constraint of the
generation. With the ScaLA-fr names:
  * ``scala_fr_v17_bare``: EuroEval 17.6 (the version of Luciole's leaderboard entries), the answer is
    a bare label, "oui" or "non", constrained to the labels;
  * ``scala_fr_v18_json``: EuroEval 18.5.1 (from 18.2), the answer is JSON, {"label": "oui"},
    constrained to EuroEval's JSON schema;
  * ``scala_fr_v18_bare``: the 18.5.1 protocol, with a bare label (constrained) as in 17.6;
  * ``scala_fr_v18_json_free`` and ``scala_fr_v18_bare_free``: the same two formats, generated without
    constraint (which EuroEval never does for a non-reasoning model).
The test split is evaluated, as for EuroEval's leaderboard; the `_val` tasks (e.g. `scala_fr_v17_bare_val`)
evaluate the validation split instead, as for the leaderboard entries marked "(val)" (such as Luciole's).

Data: EuroEval's own datasets, at the revisions pinned by EuroEval, which are private on the Hugging
Face Hub but readable with the token that the `euroeval` package uses. They are not redistributed:
download them once into the Hugging Face cache (e.g. with `datasets.load_dataset(repo, revision=revision,
token=...)`, see `DATASETS`), then run offline. The evaluation runs are derived from them when the
task is loaded (`hf_dataset_transform`).
Private, unchanged copies are kept as `OpenLLM-France/ScaLA-fr` (revision
`c2a64ff2480ae55a41285be9a203bf35153a342c`) and `OpenLLM-France/AlloCine-EuroEval` (revision
`be4f2979e0e4d89a3fee6785b94a962030f76c78`), should
EuroEval's repositories or token become unavailable.

Protocol (EuroEval 18.5.1 and 17.6 linguistic-acceptability and sentiment-classification tasks, French
prompt, as for instruction-tuned models):
  * 10 evaluation runs, as EuroEval's iterations: each run scores a bootstrap resample of the
    test split, with its own 12 few-shot examples drawn from a resample of the train split
    (one example of each label in turn, then shuffled; among texts shorter than 512 characters in
    18.5.1, among all of them in 17.6). The resamples reproduce EuroEval's `load_data` and
    `extract_few_shot_examples` (seed 4242). The scores are the mean over the runs, and
    `<metric>_stderr` the standard error over the runs (EuroEval displays 1.96 times this standard error).
  * Each few-shot example is a user turn (the instruction with the text, newlines replaced by spaces)
    followed by an assistant turn with the gold answer, as the instruction asks: as JSON,
    `{"label": "oui"}` (correct) or `{"label": "non"}` (incorrect) for ScaLA-fr,
    `{"label": "négatif"}` or `{"label": "positif"}` for AlloCiné (18.5.1); or bare, `oui`, after
    « Répondez par 'oui' ou 'non', et rien d'autre. » (17.6).
  * Generation: at most 10 new tokens (17.6) or 50 (18.5.1, either format), constrained by vLLM's
    structured outputs to the labels (bare) or to the JSON schema `{"label": <one of the labels>}`
    (JSON), except in the `_free` variants. The generation of reasoning ("thinking") models is never
    constrained, as in EuroEval, so for them a `_free` variant is the same as its constrained one;
    other backends ignore the constraint.
  * Prediction: the answer (bare), or the label of the last JSON object with a string "label" (JSON);
    then the content of a `\\boxed{}`, a candidate label the answer starts with, or the closest
    candidate by EuroEval's weighted edit distance. EuroEval reads the label from the top-20 logprobs at the
    label position when it can; with the constrained generation (and vLLM listing the sampled token
    first) this is the label of the generated JSON, so the generation is parsed directly here.
  * Metrics, per run: `mcc` (Matthews correlation coefficient, EuroEval's main score) and
    `macro_f1` (F1 averaged over the labels).

Differences with EuroEval:
  * Generation parameters come from the lighteval model arguments; EuroEval uses greedy decoding
    unless the model's generation config sets the temperature, top-p, top-k or repetition penalty.
  * Reasoning models: EuroEval allows 8192 new tokens in all; here the reasoning has its own budget
    (`thinking_budget`) and the answer 50 tokens (10 in 17.6).
  * 17.6 variants: the datasets are those of the revisions pinned by 18.5.1, and the label is read from
    the generated text rather than from the logprobs of its first token (the same label, since the
    generation is constrained to the labels).
  * Base (non-chat) models get EuroEval's instruction prompt as plain text, not its base-model prompt
    (which is scored from the logprobs of a bare label).
"""

import ast
import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import partial

import numpy as np
from datasets import Dataset, DatasetDict

from lighteval.metrics.metrics_sample import SampleLevelComputation
from lighteval.metrics.utils.metric_utils import CorpusLevelMetricGrouping
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc, SamplingMethod


SEED = 4242
NUM_ITERATIONS = 10
NUM_FEW_SHOT = 12
OUTPUT_KEY = "label"
# The answer format of each version of EuroEval's protocol: a bare label (17.6) or JSON (18.5.1).
VERSION_FORMATS = {"v17": "bare", "v18": "json"}
# The variants of each dataset: (version, format, constrained). First EuroEval's two protocols as they
# are, then the 18.5.1 protocol with the other format, and both formats without constraint.
VARIANTS = (
    ("v17", "bare", True),
    ("v18", "json", True),
    ("v18", "bare", True),
    ("v18", "json", False),
    ("v18", "bare", False),
)
# At most this many new tokens, per version (EuroEval's `max_generated_tokens`).
GENERATION_SIZE = {"v17": 10, "v18": 50}


@dataclass(frozen=True)
class ClassificationDataset:
    """An EuroEval label-classification dataset: its data, labels and French instruction."""

    repo: str
    revision: str
    # EuroEval's labels (in its order) and their French prompt labels.
    labels: tuple[str, ...]
    prompt_labels: dict[str, str] = field(hash=False)
    # The instruction, with the text (`{text}`) and the JSON answers (`{labels_str}`).
    instruction: str

    @property
    def labels_str(self) -> str:
        """The JSON answers, joined as EuroEval's `get_labels_str` ("A ou B")."""
        return self.format_labels_str("json")

    def format_labels_str(self, fmt: str) -> str:
        """The answers in the format `fmt`, joined as EuroEval's `get_labels_str`: `'oui' ou 'non'` (bare), or JSON."""
        labels = [self.prompt_labels[label] for label in self.labels]
        if fmt == "bare":
            return " ou ".join(f"'{label}'" for label in labels)
        return " ou ".join(json.dumps({OUTPUT_KEY: label}, ensure_ascii=False) for label in labels)

    def grammar(self, fmt: str) -> dict:
        """EuroEval's structured-output constraint for the format `fmt`: the labels (bare) or the JSON schema."""
        if fmt == "bare":
            return {
                "type": "regex",
                "value": "(" + "|".join(re.escape(self.prompt_labels[label]) for label in self.labels) + ")",
            }
        return {"type": "json", "value": self.json_schema}

    @property
    def json_schema(self) -> dict:
        """EuroEval's structured-output schema for label classification."""
        return {
            "type": "object",
            "properties": {
                OUTPUT_KEY: {"type": "string", "enum": [self.prompt_labels[label] for label in self.labels]}
            },
            "required": [OUTPUT_KEY],
            "additionalProperties": False,
        }


SCALA_FR = ClassificationDataset(
    repo="EuroEval/scala-fr",
    revision="5af76237659d708f160a7ef65b459c06b68352fa",
    labels=("correct", "incorrect"),
    prompt_labels={"correct": "oui", "incorrect": "non"},
    instruction=(
        "Phrase: {text}\n\n"
        "Déterminez si la phrase est grammaticalement correcte ou non. Répondez par {labels_str}, et rien d'autre."
    ),
)
ALLOCINE = ClassificationDataset(
    repo="EuroEval/allocine-mini",
    revision="f8b3491d397993b09647f836a8ba5ca364854255",
    labels=("negative", "positive"),
    prompt_labels={"positive": "positif", "negative": "négatif"},
    instruction="Document: {text}\n\nClassez le sentiment dans le document. Répondez par {labels_str}, et rien d'autre.",
)
# Task name -> dataset.
DATASETS = {"scala_fr": SCALA_FR, "allocine": ALLOCINE}

# ScaLA-fr's values (kept as module constants).
HF_REPO = SCALA_FR.repo
HF_REVISION = SCALA_FR.revision
LABELS = list(SCALA_FR.labels)
PROMPT_LABELS = SCALA_FR.prompt_labels
INSTRUCTION_TEMPLATE = SCALA_FR.instruction
LABELS_STR = SCALA_FR.labels_str
JSON_SCHEMA = SCALA_FR.json_schema

_JSON_DICT_RE = re.compile(r"\{[^{}]*?\}", flags=re.DOTALL)
_BOXED_RE = re.compile(r"boxed\{(.*?)\}")


# --------------------------------------------------------------------------------------------------
# Evaluation runs (EuroEval's bootstrap and few-shot selection)
# --------------------------------------------------------------------------------------------------


def _shuffled(rows: list[dict], seed: int) -> list[dict]:
    """`datasets.Dataset.shuffle(seed=seed)`: a permutation drawn by `np.random.default_rng(seed)`."""
    return [rows[idx] for idx in np.random.default_rng(seed).permutation(len(rows))]


def extract_few_shot_examples(
    train: list[dict],
    iteration: int,
    num_few_shots: int = NUM_FEW_SHOT,
    labels: tuple[str, ...] = SCALA_FR.labels,
    version: str = "v18",
) -> list[dict]:
    """The few-shot examples of an evaluation run, as EuroEval's `extract_few_shot_examples` for classification.

    `train` is the run's bootstrap resample of the train split. In 18.5.1 the examples are drawn from
    the short ones (shuffled again); in 17.6 the short ones are counted but not used.
    """
    seed = SEED + iteration
    train = _shuffled(train, seed)
    for max_num_chars in [512, 1024, 2048, 4096, 8192]:
        short = [row for row in train if len(row["text"]) < max_num_chars]
        if len(short) >= num_few_shots:
            break
    else:
        raise ValueError("Could not find enough short examples for few-shot learning.")
    pool = _shuffled(short, seed) if version == "v18" else train
    examples: list[dict] = []
    label_idx = 0
    labels_with_no_samples: set[str] = set()
    while len(examples) < num_few_shots and pool:
        if len(labels_with_no_samples) == len(labels):
            raise ValueError("Could not find enough examples of each label for few-shot learning.")
        label = labels[label_idx % len(labels)]
        label_idx += 1
        candidates = [row for row in pool if str(row["label"]).lower() == label.lower()]
        if not candidates:
            labels_with_no_samples.add(label)
            continue
        example = candidates[0]
        examples.append(example)
        pool = [row for row in pool if row["text"] != example["text"]]
    # EuroEval: random.seed(seed); random.shuffle(examples)
    random.Random(seed).shuffle(examples)
    return examples


def euroeval_iterations(
    dataset: DatasetDict, spec: ClassificationDataset = SCALA_FR, split: str = "test", version: str = "v18"
) -> DatasetDict:
    """EuroEval's 10 evaluation runs of the `split` split ("test" or "val"), with their few-shot examples.

    Reproduces `euroeval.data_loading.load_data`: the evaluated split replaces the test split, then
    the train, val and test splits are bootstrapped in this order with `np.random.default_rng(4242)`.
    Returns a dataset with a single `test` split,
    one row per distinct text of each run: `iteration`, `index` (row in the evaluated split),
    `count` (number of draws), `text`, `label`, `fewshot_texts` and `fewshot_labels`.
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
        few_shots = extract_few_shot_examples(train, iteration, labels=spec.labels, version=version)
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


def json_answer(label: str, spec: ClassificationDataset = SCALA_FR) -> str:
    """The gold answer of a text (one of EuroEval's labels, e.g. "correct") as EuroEval's few-shot JSON."""
    return json.dumps({OUTPUT_KEY: spec.prompt_labels[label]}, ensure_ascii=False)


def answer(label: str, spec: ClassificationDataset = SCALA_FR, fmt: str = "json") -> str:
    """The gold answer of a text in the format `fmt`: the bare prompt label ("oui", as in 17.6), or JSON."""
    return spec.prompt_labels[label] if fmt == "bare" else json_answer(label, spec)


def _text_doc(text: str, label: str, task_name: str | None, spec: ClassificationDataset, fmt: str = "json") -> Doc:
    return Doc(
        task_name=task_name,
        # EuroEval replaces the newlines of the text by spaces.
        query=spec.instruction.format(text=text.replace("\n", " ").strip(), labels_str=spec.format_labels_str(fmt)),
        choices=[answer(label, spec, fmt)],
        gold_index=0,
        specific={"label": label},
    )


def classification_prompt(
    line: dict, task_name: str | None = None, spec: ClassificationDataset = SCALA_FR, fmt: str = "json"
) -> Doc:
    """A text of one evaluation run, with the run's few-shot examples, in the answer format `fmt`."""
    doc = _text_doc(line["text"], line["label"], task_name, spec, fmt)
    doc.specific.update(
        iteration=line["iteration"],
        index=line["index"],
        count=line["count"],
        fixed_fewshot_samples=True,
    )
    doc.fewshot_samples = [
        _text_doc(text, label, task_name, spec, fmt)
        for text, label in zip(line["fewshot_texts"], line["fewshot_labels"])
    ]
    return doc


def scala_fr_prompt(line: dict, task_name: str | None = None) -> Doc:
    """A ScaLA-fr sentence of one evaluation run, with the run's few-shot examples."""
    return classification_prompt(line, task_name, SCALA_FR)


# --------------------------------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------------------------------


def extract_classification_label(text: str) -> str | None:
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


def predict_label(generation: str, spec: ClassificationDataset = SCALA_FR, fmt: str = "json") -> str:
    """The predicted label (one of EuroEval's labels), as EuroEval's `extract_labels_from_generation`.

    A JSON answer is read only in the JSON format, as in 18.5.1 (17.6 reads the bare answer).
    """
    candidates = [spec.prompt_labels[label] for label in spec.labels]
    prediction = generation
    if fmt == "json" and (json_label := extract_classification_label(prediction)) is not None:
        prediction = json_label
    if (boxed := _BOXED_RE.search(prediction)) is not None:
        prediction = boxed.group(1)
    prefixed = [candidate for candidate in candidates if prediction.lower().startswith(candidate.lower())]
    if prefixed:
        best = prefixed[0]
    else:
        # Insertions and substitutions are heavily penalised: the label must be in the answer.
        distances = {
            candidate: weighted_edit_distance(
                prediction.lower(), candidate.lower(), insertion=1000, deletion=1, substitution=1000
            )
            for candidate in candidates
        }
        best = min(distances, key=lambda candidate: distances[candidate])
    return next(label for label in spec.labels if spec.prompt_labels[label] == best)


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


def macro_f1(golds: list[str], preds: list[str]) -> float:
    """F1 averaged over the labels seen in the golds or predictions (`sklearn` macro F1, 0 when undefined)."""
    scores = []
    for label in sorted(set(golds) | set(preds)):
        true_positives = sum(gold == label and pred == label for gold, pred in zip(golds, preds))
        n_pred, n_gold = sum(pred == label for pred in preds), sum(gold == label for gold in golds)
        scores.append(2 * true_positives / (n_pred + n_gold) if n_pred + n_gold else 0.0)
    return sum(scores) / len(scores)


class ScalaPreparator(SampleLevelComputation):
    """Per sample: the gold and predicted labels, with the sample's run and number of draws."""

    def __init__(self, spec: ClassificationDataset = SCALA_FR, fmt: str = "json"):
        self.spec = spec
        self.fmt = fmt

    def compute(self, doc: Doc, model_response, **kwargs) -> dict:
        texts = getattr(model_response, "final_text", None) or getattr(model_response, "text", None) or [""]
        item = {
            "gold": doc.specific["label"],
            "pred": predict_label(texts[0], self.spec, self.fmt),
            "iteration": doc.specific["iteration"],
            "count": doc.specific["count"],
        }
        return {"mcc": item, "macro_f1": item}


class IterationsScore:
    """Mean and standard error over the evaluation runs of a corpus-level score (as EuroEval's scores).

    Each run's score is computed on its bootstrap resample: every text counted as many times as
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
    "macro_f1": IterationsScore("macro_f1", macro_f1),
}


def _metrics(spec: ClassificationDataset, fmt: str = "json") -> CorpusLevelMetricGrouping:
    return CorpusLevelMetricGrouping(
        metric_name=list(CORPUS_FUNCTIONS),
        higher_is_better=dict.fromkeys(CORPUS_FUNCTIONS, True),
        category=SamplingMethod.GENERATIVE,
        sample_level_fn=ScalaPreparator(spec, fmt),
        corpus_level_fn=CORPUS_FUNCTIONS,
    )


def task_name(base: str, version: str, fmt: str, constrained: bool, split: str = "test") -> str:
    """The name of a task: `<base>_<version>_<format>[_free][_val]`, e.g. `scala_fr_v18_json`."""
    return f"{base}_{version}_{fmt}" + ("" if constrained else "_free") + ("_val" if split == "val" else "")


def _task(
    base: str, spec: ClassificationDataset, version: str, fmt: str, constrained: bool, split: str = "test"
) -> LightevalTaskConfig:
    return LightevalTaskConfig(
        name=task_name(base, version, fmt, constrained, split),
        suite=["community"],
        prompt_function=partial(classification_prompt, spec=spec, fmt=fmt),
        hf_repo=spec.repo,
        hf_revision=spec.revision,
        hf_subset="default",
        hf_dataset_transform=partial(euroeval_iterations, spec=spec, split=split, version=version),
        hf_avail_splits=["test"],
        evaluation_splits=["test"],
        few_shots_split=None,
        few_shots_select=None,
        generation_size=GENERATION_SIZE[version],
        generation_grammar=spec.grammar(fmt) if constrained else None,
        metrics=[_metrics(spec, fmt)],
        version=0,
    )


TASKS_TABLE = [
    _task(base, spec, version, fmt, constrained, split)
    for base, spec in DATASETS.items()
    for version, fmt, constrained in VARIANTS
    for split in ("test", "val")
]
