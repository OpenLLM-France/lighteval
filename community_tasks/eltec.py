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
ELTeC (French named-entity recognition, EuroEval protocol)

dataset:
OpenLLM-France/ELTeC-NER-fr

abstract:
Named-entity recognition on sentences from 100 French novels of the "long" 19th century (French
ELTeC NER Open Dataset, Brando, Frontini and Galleron, 2022, CC BY-SA 4.0). The dataset is rebuilt
with EuroEval's creation script (NLTK French sentence and word tokenization, 1024 train / 256 val /
1024 test sentences) and the task reproduces EuroEval's generative NER protocol for instruction-tuned
models: the model is asked to return a JSON dictionary with the keys 'personne', 'lieu',
'organisation' and 'divers', each mapping to the list of entities of that type, exactly as they
appear in the sentence.

languages:
french

tags:
named-entity-recognition, french, literature

paper:
https://euroeval.com/datasets/french/#eltec

--------------------------------------------------------------------------------------------------
How to run (8-shot, as in EuroEval)::

    lighteval vllm "model_name=..." "community|eltec|8" --custom-tasks community_tasks/eltec.py

The test split is evaluated, as for EuroEval's leaderboard; `eltec_val` evaluates the validation split
instead, as for the leaderboard entries marked "(val)" (such as Luciole's). Its runs are derived from
the `default` configuration when the task is loaded, as the dataset's `iterations` configuration was.

The dataset is private: it needs a Hugging Face token with access to it, or a copy in the cache.

Protocol (EuroEval 18.5.1 named-entity-recognition task, French prompt, as for instruction-tuned
models):
  * 10 evaluation runs, as EuroEval's iterations: each run scores a bootstrap resample of the test
    split, with its own 8 few-shot examples drawn from a resample of the train split (the dataset's
    `iterations` configuration holds one row per distinct sentence of each run, with its number of draws
    and the run's few-shot examples, and was checked against EuroEval's code). The scores are the
    mean over the runs, and `<metric>_stderr` the standard error over the runs (EuroEval displays
    1.96 times this standard error).
  * Each few-shot example is a user turn (the instruction with the sentence) followed by an assistant
    turn with the gold JSON (all keys present, empty lists included).
  * Generation: at most 128 new tokens, constrained to EuroEval's JSON schema (the four keys, each a
    list of at most 5 strings) with vLLM's structured outputs. As in EuroEval, the generation of
    reasoning ("thinking") models is not constrained; other backends ignore the schema.
  * Extraction (as EuroEval 17.0 to 18.5.1): the first flat JSON dictionary of the answer is parsed
    (unknown keys and non-list values are ignored), and each word of an entity is matched as a
    substring of the sentence tokens (see `extract_labels_from_generation`). EuroEval's main branch
    switched to exact contiguous matching on 2026-12-08, after its 18.5.1 release; the published
    leaderboard numbers all use the former.
  * Metrics (micro-F1 over entities; `_no_misc`: MISC ('divers') entities removed from both the
    predictions and the gold; EuroEval lists `micro_f1_no_misc` first):
      - `micro_f1`, `micro_f1_no_misc`: EuroEval's numbers. EuroEval passes lower-case tags ("b-per",
        "o") to seqeval, which only recognises upper-case B-/I-/O: entities are then split on changes
        of type only (two adjacent entities of the same type merge) and runs of "o" count as entities
        of type "_".
      - `ner_f1`, `ner_f1_no_misc`: the standard entity-level F1 (seqeval on upper-case tags).

Differences with EuroEval:
  * Generation parameters come from the lighteval model arguments; EuroEval uses greedy decoding
    unless the model's generation config sets the temperature, top-p, top-k or repetition penalty.
  * Reasoning models: EuroEval allows 8192 new tokens in all (no 128-token limit on the answer);
    here the reasoning has its own budget (`thinking_budget`, default 5000) and the answer the rest
    of the 8192 tokens (3192 with the default reasoning budget).
  * Base (non-chat) models get EuroEval's instruction prompt as plain text, not its base-model prompt.
  * The dataset is rebuilt from the source release with the novels processed in sorted order (the
    original script depends on Python's hash seed); its sentences may differ from EuroEval's private
    copy.
"""

import ast
import itertools
import json
import random
import re

import numpy as np
from datasets import Dataset, DatasetDict

from lighteval.metrics.metrics_sample import SampleLevelComputation
from lighteval.metrics.utils.metric_utils import CorpusLevelMetricGrouping
from lighteval.models.thinking import DEFAULT_THINKING_BUDGET
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc, SamplingMethod


HF_REPO = "OpenLLM-France/ELTeC-NER-fr"
HF_REVISION = "0affeae3805b170bb683d01f3bbcdf34d60cb88e"

NUM_ITERATIONS = 10
NUM_FEW_SHOT_EXAMPLES = 8
SEED = 4242
# The B- tags of EuroEval's NER task, in the order of its labels.
B_LABELS = ["b-loc", "b-org", "b-per", "b-misc"]

# EuroEval lifts the answer limit of reasoning models: they get 8192 new tokens in all (reasoning and
# answer). Here the reasoning has its own budget, so with the default one the answer gets the rest.
EUROEVAL_REASONING_MAX_TOKENS = 8192
THINKING_GENERATION_SIZE = EUROEVAL_REASONING_MAX_TOKENS - DEFAULT_THINKING_BUDGET

# Prompt labels of EuroEval's French NER template, in its order (used for the keys of the JSON).
PROMPT_LABELS = {"per": "personne", "loc": "lieu", "org": "organisation", "misc": "divers"}
TAG_FROM_PROMPT_LABEL = {label: tag for tag, label in PROMPT_LABELS.items()}

LABELS_STR = "'personne', 'lieu', 'organisation' et 'divers'"

INSTRUCTION_TEMPLATE = (
    "Sentence: {text}\n\n"
    "Identifiez les entités nommées dans la phrase. Vous devez produire ceci sous forme de dictionnaire "
    "JSON avec les clés {labels_str}. Les valeurs doivent être des listes des entités nommées de ce "
    "type, exactement comme elles apparaissent dans la phrase."
)


# EuroEval's structured-output schema for NER (`pydantic.create_model("AnswerFormat", ...)` with a
# `conlist(str, max_length=5)` per key), as produced by its `model_json_schema()`.
JSON_SCHEMA = {
    "properties": {
        label: {"items": {"type": "string"}, "maxItems": 5, "title": label.capitalize(), "type": "array"}
        for label in PROMPT_LABELS.values()
    },
    "required": list(PROMPT_LABELS.values()),
    "title": "AnswerFormat",
    "type": "object",
}

_JSON_DICT_RE = re.compile(r"\{[^{}]*?\}", flags=re.DOTALL)


def serialise_ner_tags(tokens: list[str], labels: list[str]) -> str:
    """Serialise BIO tags into the gold JSON answer (every key present, empty lists included)."""
    tagged: dict[str, list[str]] = {prompt_label: [] for prompt_label in PROMPT_LABELS.values()}
    for token, label in zip(tokens, labels):
        label = label.lower()
        if label == "o" or label[2:] not in PROMPT_LABELS:
            continue
        prompt_label = PROMPT_LABELS[label[2:]]
        if label.startswith("b-"):
            tagged[prompt_label].append(token)
        elif label.startswith("i-") and tagged[prompt_label]:
            tagged[prompt_label][-1] += " " + token
    return json.dumps(tagged, ensure_ascii=False)


def _sentence_doc(tokens: list[str], labels: list[str], task_name: str | None) -> Doc:
    labels = [label.lower() for label in labels]
    text = " ".join(tokens).replace("\n", " ").strip()
    return Doc(
        task_name=task_name,
        query=INSTRUCTION_TEMPLATE.format(text=text, labels_str=LABELS_STR),
        choices=[serialise_ner_tags(tokens, labels)],
        gold_index=0,
        specific={"tokens": list(tokens), "labels": labels},
    )


def eltec_prompt(line: dict, task_name: str | None = None) -> Doc:
    """A sentence of one evaluation run (row of the `iterations` configuration), with the run's few-shot examples."""
    doc = _sentence_doc(list(line["tokens"]), list(line["labels"]), task_name)
    doc.specific.update(
        iteration=line["iteration"],
        index=line["index"],
        count=line["count"],
        fixed_fewshot_samples=True,
    )
    doc.fewshot_samples = [
        _sentence_doc(list(tokens), list(labels), task_name)
        for tokens, labels in zip(line["fewshot_tokens"], line["fewshot_labels"])
    ]
    return doc


def extract_json_dict(text: str) -> dict | None:
    """Return the first flat dictionary found in `text`, or None."""
    match = _JSON_DICT_RE.search(text)
    if match is None:
        return None
    candidate = match.group()
    for parse in (json.loads, ast.literal_eval):
        try:
            parsed = parse(candidate)
        except Exception:
            continue
        if isinstance(parsed, dict) and all(isinstance(key, str) for key in parsed):
            return parsed
    return None


def extract_labels_from_generation(tokens: list[str], generation: str) -> list[str]:
    """Turn the generated JSON into BIO tags aligned with `tokens`, as EuroEval 18.5.1 does.

    Port of `euroeval.task_group_utils.token_classification.extract_labels_from_generation`
    (releases 17.0 to 18.5.1): every word of an entity is looked for as a substring of every token.
    Each token containing the entity's first word gets `b-<type>`; a token containing a later word
    gets `i-<type>` if it is still `o` and the previous token (the last one, for the first token)
    has the same type.
    """
    predicted = ["o"] * len(tokens)
    prediction = extract_json_dict(generation)
    if prediction is None:
        return predicted
    for prompt_label, entities in prediction.items():
        if not isinstance(entities, list) or prompt_label not in TAG_FROM_PROMPT_LABEL:
            continue
        tag = TAG_FROM_PROMPT_LABEL[prompt_label]
        for entity in entities:
            for word_idx, word in enumerate(str(entity).split()):
                for token_idx, token in enumerate(tokens):
                    if word in token:
                        if word_idx == 0:
                            predicted[token_idx] = f"b-{tag}"
                        elif predicted[token_idx] == "o" and predicted[token_idx - 1][2:] == tag:
                            predicted[token_idx] = f"i-{tag}"
    return predicted


def seqeval_entities(seq: list[str]) -> set[tuple[str, int, int]]:
    """Chunks (type, start, end) found by seqeval's default (conlleval) mode in a flat tag sequence.

    Port of `seqeval.metrics.sequence_labeling.get_entities` (MIT license, without the suffix scheme
    and the E-/S- tags, never produced here). seqeval only recognises the upper-case prefixes B-, I-
    and the tag O: lower-case tags such as EuroEval's are chunked by changes of type only, and runs
    of "o" become chunks of type "_".
    """
    entities = set()
    prev_tag, prev_type, begin = "O", "", 0
    for idx, chunk in enumerate([*seq, "O"]):
        tag = chunk[0]
        type_ = chunk[1:].split("-", maxsplit=1)[-1] or "_"
        chunk_end = (prev_tag in ("B", "I") and tag in ("B", "O")) or (
            prev_tag not in ("O", ".") and prev_type != type_
        )
        if chunk_end:
            entities.add((prev_type, begin, idx - 1))
        chunk_start = tag == "B" or (prev_tag == "O" and tag == "I") or (tag not in ("O", ".") and prev_type != type_)
        if chunk_start:
            begin = idx
        prev_tag, prev_type = tag, type_
    return entities


def seqeval_micro_f1(golds: list[list[str]], preds: list[list[str]]) -> float:
    """seqeval's micro-averaged F1 (`overall_f1` of the `evaluate` seqeval metric).

    As seqeval does, the sentences are concatenated with an "O" separator before chunking.
    """
    gold_entities = seqeval_entities([tag for sentence in golds for tag in [*sentence, "O"]])
    pred_entities = seqeval_entities([tag for sentence in preds for tag in [*sentence, "O"]])
    n_correct = len(gold_entities & pred_entities)
    if n_correct == 0:
        return 0.0
    precision, recall = n_correct / len(pred_entities), n_correct / len(gold_entities)
    return 2 * precision * recall / (precision + recall)


def _without_misc(tags: list[str]) -> list[str]:
    return ["o" if tag.endswith("misc") else tag for tag in tags]


def _corpus_f1(items: list[tuple[list[str], list[str]]], euroeval: bool) -> float:
    golds = [list(gold) for gold, _ in items]
    preds = [list(pred) for _, pred in items]
    if euroeval:
        # EuroEval scores 1 when no tag at all is an entity, and passes its lower-case tags to seqeval.
        if all(tag == "o" for sentence in golds + preds for tag in sentence):
            return 1.0
    else:
        golds = [[tag.upper() for tag in sentence] for sentence in golds]
        preds = [[tag.upper() for tag in sentence] for sentence in preds]
    return seqeval_micro_f1(golds, preds)


def euroeval_micro_f1(items: list[tuple[list[str], list[str]]]) -> float:
    """EuroEval's NER micro-F1, its handling of lower-case tags by seqeval included."""
    return _corpus_f1(items, euroeval=True)


def ner_micro_f1(items: list[tuple[list[str], list[str]]]) -> float:
    """Standard entity-level micro-F1 (seqeval on upper-case BIO tags)."""
    return _corpus_f1(items, euroeval=False)


class EltecNerPreparator(SampleLevelComputation):
    """Per sample: the gold and predicted BIO tags (with and without MISC), with its run and draws."""

    def compute(self, doc: Doc, model_response, **kwargs) -> dict:
        texts = getattr(model_response, "final_text", None) or getattr(model_response, "text", None) or [""]
        gold = list(doc.specific["labels"])
        pred = extract_labels_from_generation(list(doc.specific["tokens"]), texts[0])
        run = {"iteration": doc.specific["iteration"], "count": doc.specific["count"]}
        with_misc = {"gold": gold, "pred": pred, **run}
        no_misc = {"gold": _without_misc(gold), "pred": _without_misc(pred), **run}
        return {"micro_f1": with_misc, "micro_f1_no_misc": no_misc, "ner_f1": with_misc, "ner_f1_no_misc": no_misc}


class IterationsF1:
    """Mean and standard error over the evaluation runs of a corpus-level F1 (as EuroEval's scores).

    Each run's F1 is computed on its bootstrap resample: every sentence counted as many times as it
    was drawn. Returns a dict, so lighteval reports `<name>_stderr` as is, without bootstrapping it.
    """

    def __init__(self, name: str, euroeval: bool):
        self.name = name
        self.euroeval = euroeval
        self.__name__ = f"{name}_over_iterations"

    def __call__(self, items: list[dict]) -> dict[str, float]:
        runs: dict[int, list[tuple[list[str], list[str]]]] = {}
        for item in items:
            runs.setdefault(item["iteration"], []).extend([(item["gold"], item["pred"])] * item["count"])
        scores = [_corpus_f1(runs[iteration], euroeval=self.euroeval) for iteration in sorted(runs)]
        mean = sum(scores) / len(scores)
        if len(scores) > 1:
            variance = sum((score - mean) ** 2 for score in scores) / (len(scores) - 1)
            stderr = (variance / len(scores)) ** 0.5
        else:
            stderr = float("nan")
        return {self.name: mean, f"{self.name}_stderr": stderr}


CORPUS_FUNCTIONS = {
    "micro_f1": IterationsF1("micro_f1", euroeval=True),
    "micro_f1_no_misc": IterationsF1("micro_f1_no_misc", euroeval=True),
    "ner_f1": IterationsF1("ner_f1", euroeval=False),
    "ner_f1_no_misc": IterationsF1("ner_f1_no_misc", euroeval=False),
}

eltec_metrics = CorpusLevelMetricGrouping(
    metric_name=list(CORPUS_FUNCTIONS),
    higher_is_better=dict.fromkeys(CORPUS_FUNCTIONS, True),
    category=SamplingMethod.GENERATIVE,
    sample_level_fn=EltecNerPreparator(),
    corpus_level_fn=CORPUS_FUNCTIONS,
)


eltec = LightevalTaskConfig(
    name="eltec",
    suite=["community"],
    prompt_function=eltec_prompt,
    hf_repo=HF_REPO,
    hf_revision=HF_REVISION,
    hf_subset="iterations",
    hf_avail_splits=["test"],
    evaluation_splits=["test"],
    few_shots_split=None,
    few_shots_select=None,
    generation_size=128,
    thinking_generation_size=THINKING_GENERATION_SIZE,
    generation_grammar={"type": "json", "value": JSON_SCHEMA},
    metrics=[eltec_metrics],
    version=1,
)


def extract_few_shot_examples(train: Dataset, iteration: int) -> list[dict]:
    """Few-shot examples of a run, as EuroEval's `extract_few_shot_examples` for NER.

    Shuffle the (bootstrapped) train split with seed 4242 + iteration, take one not-yet-used
    example per entity type in turn, then shuffle the examples with the same seed.
    """
    seed = SEED + iteration
    shuffled_train = train.shuffle(seed=seed)
    labels = itertools.cycle(B_LABELS)
    examples: list[dict] = []
    labels_with_no_samples: set[str] = set()
    while len(examples) < NUM_FEW_SHOT_EXAMPLES and len(shuffled_train) > 0:
        if len(labels_with_no_samples) == len(B_LABELS):
            break
        label = next(labels)
        possible = shuffled_train.filter(lambda x: label in [str(tag).lower() for tag in x["labels"]])
        if len(possible) == 0:
            labels_with_no_samples.add(label)
            continue
        example = possible.select(range(1))[0]
        examples.append(example)
        shuffled_train = shuffled_train.filter(lambda x: x["tokens"] != example["tokens"])
    # EuroEval: random.seed(seed); random.shuffle(examples)
    random.Random(seed).shuffle(examples)
    return examples


def euroeval_iterations(dataset: DatasetDict, split: str = "val") -> DatasetDict:
    """EuroEval's 10 evaluation runs of the `split` split, with their few-shot examples.

    Reproduces `euroeval.data_loading.load_data`: the evaluated split replaces the test split, then
    the train, val and test splits are bootstrapped in this order with `np.random.default_rng(4242)`.
    Returns a dataset with a single `test` split with the columns of the `iterations` configuration
    (which holds the runs of the test split).
    """
    splits = {"train": dataset["train"], "val": dataset["val"], "test": dataset[split]}
    rng = np.random.default_rng(SEED)
    bootstrap = {name: rng.integers(0, len(ds), size=(NUM_ITERATIONS, len(ds))) for name, ds in splits.items()}
    rows = []
    for iteration in range(NUM_ITERATIONS):
        examples = extract_few_shot_examples(splits["train"].select(bootstrap["train"][iteration]), iteration)
        indices, counts = np.unique(bootstrap["test"][iteration], return_counts=True)
        for index, count in zip(indices.tolist(), counts.tolist()):
            row = splits["test"][index]
            rows.append(
                {
                    "iteration": iteration,
                    "index": index,
                    "count": count,
                    "tokens": row["tokens"],
                    "labels": row["labels"],
                    "fewshot_tokens": [example["tokens"] for example in examples],
                    "fewshot_labels": [example["labels"] for example in examples],
                }
            )
    return DatasetDict({"test": Dataset.from_list(rows)})


eltec_val = LightevalTaskConfig(
    name="eltec_val",
    suite=["community"],
    prompt_function=eltec_prompt,
    hf_repo=HF_REPO,
    hf_revision=HF_REVISION,
    hf_subset="default",
    hf_dataset_transform=euroeval_iterations,
    hf_avail_splits=["test"],
    evaluation_splits=["test"],
    few_shots_split=None,
    few_shots_select=None,
    generation_size=128,
    thinking_generation_size=THINKING_GENERATION_SIZE,
    generation_grammar={"type": "json", "value": JSON_SCHEMA},
    metrics=[eltec_metrics],
    version=1,
)

TASKS_TABLE = [eltec, eltec_val]
