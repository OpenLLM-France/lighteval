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
FQuAD and OrangeSum (French reading comprehension and summarization, EuroEval protocol)

dataset:
EuroEval/fquad-mini, EuroEval/orange-sum-mini

abstract:
Two EuroEval tasks where the model writes a free-form answer.
FQuAD (reading comprehension): questions on paragraphs of the French Wikipedia, answered by a span
of the paragraph (FQuAD 1.1; EuroEval uses 1024 questions of its train split for training, and 256
and 2048 questions of its validation split for its val and test splits). The model answers in at
most 3 words.
OrangeSum (summarization): news articles of Orange Actu with the abstract written by the journalists
(EuroEval uses 1024 train, 256 val and 1024 test articles); the model writes a summary.

languages:
french

tags:
reading-comprehension, question-answering, summarization, french

paper:
https://euroeval.com/datasets/french/#fquad
https://euroeval.com/datasets/french/#orange-sum

--------------------------------------------------------------------------------------------------
How to run (as in EuroEval: 4-shot for FQuAD, 1-shot for OrangeSum)::

    lighteval vllm "model_name=..." "community|fquad|4" --custom-tasks community_tasks/fquad_orange_sum.py
    lighteval vllm "model_name=..." "community|orange_sum|1" --custom-tasks community_tasks/fquad_orange_sum.py

The test split is evaluated, as for EuroEval's leaderboard; the `_val` tasks (`fquad_val`,
`orange_sum_val`) evaluate the validation split instead, as for the leaderboard entries marked "(val)"
(such as Luciole's).

Data: EuroEval's own datasets, at the revisions pinned by EuroEval, which are private on the Hugging
Face Hub but readable with the token that the `euroeval` package uses. They are not redistributed:
download them once into the Hugging Face cache (e.g. with `datasets.load_dataset(repo, revision=revision,
token=...)`, see `DATASETS`), then run offline. The evaluation runs are derived from them when the
task is loaded (`hf_dataset_transform`).
Private, unchanged copies are kept as `OpenLLM-France/FQuAD-EuroEval` (revision
`cd5e78408f9366c6511995be88b2468a5e0b5584`) and `OpenLLM-France/OrangeSum-EuroEval` (revision
`40bdbf73a73ac27b1680a7e5593c803ea57fea89`), should EuroEval's repositories or token become unavailable.

Protocol (EuroEval 18.5.1 reading-comprehension and summarization tasks, French prompt, as for
instruction-tuned models):
  * 10 evaluation runs, as EuroEval's iterations: each run scores a bootstrap resample of the test
    split, with its own few-shot examples drawn from a resample of the train split, as EuroEval's
    `load_data` and `extract_few_shot_examples` (seed 4242): FQuAD takes 4 examples with distinct
    paragraphs shorter than 512 characters, OrangeSum 1 example, then they are shuffled.
  * Each few-shot example is a user turn (the instruction) followed by an assistant turn with the
    gold answer (FQuAD: the first gold answer; OrangeSum: the journalists' abstract).
    FQuAD: « Texte: {paragraph}\\n\\nRépondez à la question suivante sur le texte ci-dessus en 3 mots
    maximum.\\n\\nQuestion: {question} », with the newlines of the paragraph and question replaced
    by spaces. OrangeSum: « Document: {article}\\n\\nRédigez un résumé du document ci-dessus. », with
    the runs of newlines of the article reduced to one.
  * Generation: at most 32 new tokens (FQuAD) or 256 (OrangeSum); the answer is stripped.
  * Metrics, per run, as EuroEval's:
      - FQuAD: `f1` (token F1 between the answer and the best gold answer, EuroEval's main score)
        and `em` (exact match), after SQuAD's normalisation (lowercase, no punctuation, no English
        articles, single spaces), as Hugging Face's `squad_v2` metric. As in that metric, a question
        drawn several times in a run counts once.
      - OrangeSum: `chrf3pp` (chrF++ with beta 3, EuroEval's main score) and `chrf4pp` (beta 4),
        sacrebleu's sentence-level scores averaged over the run's draws.
    The scores are in [0, 1] (EuroEval displays them multiplied by 100). They are the mean over the
    runs, and `<metric>_stderr` the standard error over the runs (EuroEval displays 1.96 times this
    standard error).

Differences with EuroEval:
  * Generation parameters come from the lighteval model arguments; EuroEval uses greedy decoding
    unless the model's generation config sets the temperature, top-p, top-k or repetition penalty.
  * Reasoning models: EuroEval allows 8192 new tokens in all (no 32- or 256-token limit on the
    answer); here the reasoning has its own budget (`thinking_budget`, default 5000) and the answer
    the rest of the 8192 tokens (3192 with the default reasoning budget).
  * Base (non-chat) models get EuroEval's instruction prompt as plain text, not its base-model prompt
    (which ends the few-shot examples with "Réponse en 3 mots maximum:" or "Résumé:", and stops at a
    blank line).
  * EuroEval 17.x scored summaries 0 when their language was not detected as French (this penalty
    was removed in EuroEval 18); it is not applied here.
"""

import collections
import random
import re
import string
from functools import partial

import numpy as np
from datasets import Dataset, DatasetDict
from sacrebleu.metrics import CHRF

from lighteval.metrics.metrics_sample import SampleLevelComputation
from lighteval.metrics.utils.metric_utils import CorpusLevelMetricGrouping
from lighteval.models.thinking import DEFAULT_THINKING_BUDGET
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc, SamplingMethod


SEED = 4242
NUM_ITERATIONS = 10

# Task name -> (repository, revision), as pinned by EuroEval 18.5.1.
DATASETS = {
    "fquad": ("EuroEval/fquad-mini", "63d5707cb93fc76edc709b399c5537663baa20df"),
    "orange_sum": ("EuroEval/orange-sum-mini", "b0c4cfb276542881793f81a7ddf9f71921402d58"),
}
NUM_FEW_SHOT = {"fquad": 4, "orange_sum": 1}
GENERATION_SIZE = {"fquad": 32, "orange_sum": 256}

# EuroEval lifts the answer limit of reasoning models: they get 8192 new tokens in all (reasoning and
# answer). Here the reasoning has its own budget, so with the default one the answer gets the rest.
EUROEVAL_REASONING_MAX_TOKENS = 8192
THINKING_GENERATION_SIZE = EUROEVAL_REASONING_MAX_TOKENS - DEFAULT_THINKING_BUDGET

FQUAD_INSTRUCTION = "Texte: {text}\n\nRépondez à la question suivante sur le texte ci-dessus en 3 mots maximum.\n\nQuestion: {question}"
ORANGE_SUM_INSTRUCTION = "Document: {text}\n\nRédigez un résumé du document ci-dessus."


# --------------------------------------------------------------------------------------------------
# Evaluation runs (EuroEval's bootstrap and few-shot selection)
# --------------------------------------------------------------------------------------------------


def _shuffled(rows: list[dict], seed: int) -> list[dict]:
    """`datasets.Dataset.shuffle(seed=seed)`: a permutation drawn by `np.random.default_rng(seed)`."""
    return [rows[idx] for idx in np.random.default_rng(seed).permutation(len(rows))]


def extract_few_shot_examples(train: list[dict], iteration: int, task: str) -> list[dict]:
    """The few-shot examples of an evaluation run, as EuroEval's `extract_few_shot_examples`.

    `train` is the run's bootstrap resample of the train split. FQuAD (question answering): examples
    with distinct paragraphs, among the shortest ones; OrangeSum (text to text): examples with
    distinct articles.
    """
    seed = SEED + iteration
    num_few_shots = NUM_FEW_SHOT[task]
    pool = _shuffled(train, seed)
    key = "context" if task == "fquad" else "text"
    if task == "fquad":
        for max_num_chars in [512, 1024, 2048, 4096, 8192]:
            short = [row for row in pool if len(row["context"]) < max_num_chars]
            if len(short) >= num_few_shots:
                break
        else:
            raise ValueError("Could not find enough short examples for few-shot learning.")
        pool = _shuffled(short, seed)
    examples: list[dict] = []
    while len(examples) < num_few_shots and pool:
        example = pool[0]
        examples.append(example)
        pool = [row for row in pool if row[key] != example[key]]
    # EuroEval: random.seed(seed); random.shuffle(examples)
    random.Random(seed).shuffle(examples)
    return examples


def euroeval_iterations(dataset: DatasetDict, task: str, split: str = "test") -> DatasetDict:
    """EuroEval's 10 evaluation runs of the `split` split ("test" or "val"), with their few-shot examples.

    Reproduces `euroeval.data_loading.load_data`: the evaluated split replaces the test split, then
    the train, val and test splits are bootstrapped in this order with `np.random.default_rng(4242)`
    (after removing the examples with an empty `text`).
    Returns a dataset with a single `test` split, one row per distinct example of each run:
    `iteration`, `index` (row in the evaluated split), `count` (number of draws), `id`, `text`, `question`,
    `answers` (FQuAD's gold answers, or OrangeSum's abstract), and `fewshot_*` lists of the same fields.
    """
    splits = {
        name: [dict(row, index=idx) for idx, row in enumerate(dataset[name])] for name in ("train", "val", "test")
    }
    splits["test"] = splits[split]
    if task == "orange_sum":
        splits = {name: [row for row in rows if len(row["text"]) > 0] for name, rows in splits.items()}
    rng = np.random.default_rng(seed=SEED)
    bootstrap = {name: rng.integers(0, len(rows), size=(NUM_ITERATIONS, len(rows))) for name, rows in splits.items()}

    def fields(row: dict) -> dict:
        if task == "fquad":
            return {
                "id": row["id"],
                "text": row["context"],
                "question": row["question"],
                "answers": list(row["answers"]["text"]),
            }
        return {"id": str(row["index"]), "text": row["text"], "question": "", "answers": [row["target_text"]]}

    keys = ("id", "text", "question", "answers")
    columns: dict[str, list] = {
        key: [] for key in ("iteration", "index", "count", *keys, *(f"fewshot_{key}" for key in keys))
    }
    for iteration in range(NUM_ITERATIONS):
        train = [splits["train"][idx] for idx in bootstrap["train"][iteration]]
        few_shots = [fields(row) for row in extract_few_shot_examples(train, iteration, task)]
        for position, count in sorted(collections.Counter(bootstrap["test"][iteration].tolist()).items()):
            row = splits["test"][position]
            columns["iteration"].append(iteration)
            columns["index"].append(row["index"])
            columns["count"].append(count)
            for key, value in fields(row).items():
                columns[key].append(value)
            for key in keys:
                columns[f"fewshot_{key}"].append([example[key] for example in few_shots])
    return DatasetDict({"test": Dataset.from_dict(columns)})


# --------------------------------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------------------------------


def _query(task: str, text: str, question: str) -> str:
    if task == "fquad":
        return FQUAD_INSTRUCTION.format(
            text=text.replace("\n", " ").strip(), question=question.replace("\n", " ").strip()
        )
    return ORANGE_SUM_INSTRUCTION.format(text=re.sub(r"\n{2,}", "\n", text).strip())


def _gold(task: str, answers: list[str]) -> str:
    """The few-shot answer: FQuAD's first gold answer, or OrangeSum's abstract (as EuroEval writes them)."""
    if task == "fquad":
        return answers[0].replace("\n", " ")
    return re.sub(r"\n{2,}", "\n", answers[0]).strip()


def euroeval_text_prompt(line: dict, task_name: str | None = None, task: str = "fquad") -> Doc:
    """An example of one evaluation run, with the run's few-shot examples."""
    doc = Doc(
        task_name=task_name,
        query=_query(task, line["text"], line["question"]),
        choices=[_gold(task, line["answers"])],
        gold_index=0,
        specific={
            "id": line["id"],
            "answers": list(line["answers"]),
            "iteration": line["iteration"],
            "index": line["index"],
            "count": line["count"],
            "fixed_fewshot_samples": True,
        },
    )
    doc.fewshot_samples = [
        Doc(task_name=task_name, query=_query(task, text, question), choices=[_gold(task, answers)], gold_index=0)
        for text, question, answers in zip(line["fewshot_text"], line["fewshot_question"], line["fewshot_answers"])
    ]
    return doc


# --------------------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------------------

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCTUATION = set(string.punctuation)


def normalize_answer(text: str) -> str:
    """SQuAD's normalisation: lowercase, no punctuation, no (English) articles, single spaces."""
    text = "".join(char for char in text.lower() if char not in _PUNCTUATION)
    return " ".join(_ARTICLES_RE.sub(" ", text).split())


def _tokens(text: str) -> list[str]:
    return normalize_answer(text).split() if text else []


def squad_exact(gold: str, prediction: str) -> int:
    return int(normalize_answer(gold) == normalize_answer(prediction))


def squad_f1(gold: str, prediction: str) -> float:
    gold_tokens, pred_tokens = _tokens(gold), _tokens(prediction)
    num_same = sum((collections.Counter(gold_tokens) & collections.Counter(pred_tokens)).values())
    if not gold_tokens or not pred_tokens:
        return float(gold_tokens == pred_tokens)
    if num_same == 0:
        return 0.0
    precision, recall = num_same / len(pred_tokens), num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def squad_scores(answers: list[str], prediction: str) -> dict[str, float]:
    """F1 and exact match against the best gold answer, as `squad_v2` (EuroEval lowercases both sides)."""
    golds = [answer.lower() for answer in answers if normalize_answer(answer)] or [""]
    prediction = prediction.lower()
    return {
        "f1": max(squad_f1(gold, prediction) for gold in golds),
        "em": float(max(squad_exact(gold, prediction) for gold in golds)),
    }


_CHRF = {name: CHRF(char_order=6, word_order=2, beta=beta) for name, beta in (("chrf3pp", 3), ("chrf4pp", 4))}


def chrf_scores(reference: str, prediction: str) -> dict[str, float]:
    """chrF++ (beta 3 and 4) of the prediction against the reference, in [0, 1] (sacrebleu's sentence score / 100)."""
    return {
        name: metric.sentence_score(hypothesis=prediction, references=[reference]).score / 100
        for name, metric in _CHRF.items()
    }


METRIC_NAMES = {"fquad": ("f1", "em"), "orange_sum": ("chrf3pp", "chrf4pp")}


class TextPreparator(SampleLevelComputation):
    """Per sample: its scores, with the sample's run, id and number of draws."""

    def __init__(self, task: str):
        self.task = task

    def compute(self, doc: Doc, model_response, **kwargs) -> dict:
        texts = getattr(model_response, "final_text", None) or getattr(model_response, "text", None) or [""]
        prediction = (texts[0] or "").strip()
        if self.task == "fquad":
            scores = squad_scores(doc.specific["answers"], prediction)
        else:
            scores = chrf_scores(doc.specific["answers"][0], prediction)
        item = {
            "scores": scores,
            "iteration": doc.specific["iteration"],
            "id": doc.specific["id"],
            "count": doc.specific["count"],
        }
        return dict.fromkeys(METRIC_NAMES[self.task], item)


class IterationsMean:
    """Mean and standard error over the evaluation runs of a sample-level score (as EuroEval's scores).

    Each run's score is the mean over its bootstrap resample: with `weighted`, every sample counted as
    many times as it was drawn (OrangeSum's chrF); otherwise once per distinct id (FQuAD, as `squad_v2`,
    which keys its scores by question id). Returns a dict, so lighteval reports `<name>_stderr` as is.
    """

    def __init__(self, name: str, weighted: bool):
        self.name = name
        self.weighted = weighted
        self.__name__ = f"{name}_over_iterations"

    def __call__(self, items: list[dict]) -> dict[str, float]:
        runs: dict[int, dict[str, tuple[float, int]]] = {}
        for item in items:
            runs.setdefault(item["iteration"], {})[item["id"]] = (item["scores"][self.name], item["count"])
        scores = []
        for iteration in sorted(runs):
            values = runs[iteration].values()
            if self.weighted:
                scores.append(sum(score * count for score, count in values) / sum(count for _, count in values))
            else:
                scores.append(sum(score for score, _ in values) / len(values))
        mean = sum(scores) / len(scores)
        if len(scores) > 1:
            variance = sum((score - mean) ** 2 for score in scores) / (len(scores) - 1)
            stderr = (variance / len(scores)) ** 0.5
        else:
            stderr = float("nan")
        return {self.name: mean, f"{self.name}_stderr": stderr}


def _metrics(task: str) -> CorpusLevelMetricGrouping:
    corpus_functions = {name: IterationsMean(name, weighted=task == "orange_sum") for name in METRIC_NAMES[task]}
    return CorpusLevelMetricGrouping(
        metric_name=list(corpus_functions),
        higher_is_better=dict.fromkeys(corpus_functions, True),
        category=SamplingMethod.GENERATIVE,
        sample_level_fn=TextPreparator(task),
        corpus_level_fn=corpus_functions,
    )


def _task(task: str, split: str = "test") -> LightevalTaskConfig:
    return LightevalTaskConfig(
        name=task + ("_val" if split == "val" else ""),
        suite=["community"],
        prompt_function=partial(euroeval_text_prompt, task=task),
        hf_repo=DATASETS[task][0],
        hf_revision=DATASETS[task][1],
        hf_subset="default",
        hf_dataset_transform=partial(euroeval_iterations, task=task, split=split),
        hf_avail_splits=["test"],
        evaluation_splits=["test"],
        few_shots_split=None,
        few_shots_select=None,
        generation_size=GENERATION_SIZE[task],
        thinking_generation_size=THINKING_GENERATION_SIZE,
        metrics=[_metrics(task)],
        version=1,
    )


TASKS_TABLE = [_task(task, split) for split in ("test", "val") for task in DATASETS]
