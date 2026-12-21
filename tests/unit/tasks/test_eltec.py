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

"""Tests of the ELTeC NER task (community_tasks/eltec.py): EuroEval's prompt, extraction and scores.

The expected F1 values were computed with seqeval (`seqeval.metrics.f1_score`), on lower-case tags
as EuroEval does for `micro_f1`, and on upper-case tags for `ner_f1`.
"""

import json
import pickle
import sys
from pathlib import Path

import pytest
from datasets import Dataset, DatasetDict

from lighteval.models.model_output import ModelResponse
from lighteval.tasks.registry import Registry


ELTEC_PATH = Path(__file__).parents[3] / "community_tasks" / "eltec.py"


@pytest.fixture(scope="module")
def eltec():
    return Registry.create_custom_tasks_module(custom_tasks=str(ELTEC_PATH))


TOKENS = ["Jean", "Valjean", "arrive", "à", "Paris", "avec", "Cosette", "."]
LABELS = ["b-per", "i-per", "o", "o", "b-loc", "o", "b-per", "o"]


def test_gold_serialisation_lists_every_key(eltec):
    gold = json.loads(eltec.serialise_ner_tags(TOKENS, LABELS))
    assert gold == {"personne": ["Jean Valjean", "Cosette"], "lieu": ["Paris"], "organisation": [], "divers": []}
    assert list(gold) == ["personne", "lieu", "organisation", "divers"]


def _row(tokens=TOKENS, labels=LABELS, iteration=3, count=2):
    fewshot = [(["Brice", "rit", "."], ["B-PER", "O", "O"]), (["À", "Rouen", "."], ["O", "B-LOC", "O"])]
    return {
        "iteration": iteration,
        "index": 7,
        "count": count,
        "tokens": tokens,
        "labels": [label.upper() for label in labels],
        "fewshot_tokens": [tokens for tokens, _ in fewshot],
        "fewshot_labels": [labels for _, labels in fewshot],
    }


def test_prompt(eltec):
    doc = eltec.eltec_prompt(_row(), "eltec")
    assert doc.query.startswith("Sentence: Jean Valjean arrive à Paris avec Cosette .\n\nIdentifiez")
    assert "les clés 'personne', 'lieu', 'organisation' et 'divers'." in doc.query
    assert doc.specific["labels"] == LABELS
    assert (doc.specific["iteration"], doc.specific["count"], doc.specific["fixed_fewshot_samples"]) == (3, 2, True)
    assert json.loads(doc.choices[0])["lieu"] == ["Paris"]
    # The few-shot examples of the run, in order, answered with their gold JSON.
    assert [fewshot.query.split("\n")[0] for fewshot in doc.fewshot_samples] == [
        "Sentence: Brice rit .",
        "Sentence: À Rouen .",
    ]
    assert json.loads(doc.fewshot_samples[1].choices[0])["lieu"] == ["Rouen"]


def test_json_schema_is_euroeval_one(eltec):
    assert eltec.eltec.generation_grammar == {"type": "json", "value": eltec.JSON_SCHEMA}
    assert eltec.JSON_SCHEMA["required"] == ["personne", "lieu", "organisation", "divers"]
    assert {prop["maxItems"] for prop in eltec.JSON_SCHEMA["properties"].values()} == {5}


@pytest.mark.parametrize(
    "generation",
    [
        '{"personne": ["Jean Valjean", "Cosette"], "lieu": ["Paris"]}',
        'Voici :\n```json\n{"personne": ["Jean Valjean", "Cosette"], "lieu": ["Paris"], "divers": []}\n```',
        "{'personne': ['Jean Valjean', 'Cosette'], 'lieu': ['Paris']}",
    ],
)
def test_extraction(eltec, generation):
    assert eltec.extract_labels_from_generation(TOKENS, generation) == LABELS


def test_extraction_later_entities_override_and_invalid_entries(eltec):
    generation = json.dumps(
        {"lieu": ["Jean"], "personne": ["Jean Valjean", "Javert"], "autre": ["Paris"], "divers": "Cosette"}
    )
    assert eltec.extract_labels_from_generation(TOKENS, generation) == ["b-per", "i-per"] + ["o"] * 6


def test_extraction_matches_substrings_as_euroeval_18_5_1(eltec):
    tokens = ["Les", "Parisiens", "aiment", "Paris", "."]
    generation = '{"lieu": ["Paris"]}'
    assert eltec.extract_labels_from_generation(tokens, generation) == ["o", "b-loc", "o", "b-loc", "o"]
    # A later word continues an entity only after a token of the same type (here none).
    assert eltec.extract_labels_from_generation(["à", "Rome", "."], '{"lieu": ["la Rome"]}') == ["o", "o", "o"]


@pytest.mark.parametrize("generation", ["", "Je ne sais pas.", "{personne: [Jean]}", '["Jean"]'])
def test_extraction_without_dictionary(eltec, generation):
    assert eltec.extract_labels_from_generation(TOKENS, generation) == ["o"] * len(TOKENS)


@pytest.mark.parametrize(
    "golds, preds, euroeval_f1, ner_f1",
    [
        ([["b-per", "b-per", "o"]], [["b-per", "b-per", "o"]], 1.0, 1.0),
        ([["b-per", "i-per", "o", "b-loc", "o", "b-misc"]], [["b-per", "o", "o", "b-loc", "o", "o"]], 0.25, 0.4),
        ([["b-loc", "o"], ["o", "b-per", "i-per"]], [["b-loc", "o"], ["o", "b-per", "o"]], 2 / 3, 0.5),
    ],
)
def test_f1_as_seqeval(eltec, golds, preds, euroeval_f1, ner_f1):
    items = list(zip(golds, preds))
    assert eltec.euroeval_micro_f1(items) == pytest.approx(euroeval_f1)
    assert eltec.ner_micro_f1(items) == pytest.approx(ner_f1)


def test_f1_without_any_entity(eltec):
    items = [(["o", "o"], ["o", "o"])]
    assert eltec.euroeval_micro_f1(items) == 1.0
    assert eltec.ner_micro_f1(items) == 0.0


def test_sample_metric_removes_misc(eltec):
    tokens, labels = ["Le", "Figaro", "à", "Paris"], ["o", "b-misc", "o", "b-loc"]
    doc = eltec.eltec_prompt(_row(tokens, labels), "eltec")
    response = ModelResponse(text=['{"divers": ["Figaro"], "lieu": ["Paris"]}'])
    out = eltec.EltecNerPreparator().compute(doc=doc, model_response=response)
    no_misc = ["o", "o", "o", "b-loc"]
    assert out["micro_f1"] == {"gold": labels, "pred": labels, "iteration": 3, "count": 2}
    assert out["micro_f1_no_misc"] == {"gold": no_misc, "pred": no_misc, "iteration": 3, "count": 2}
    assert out["ner_f1"] == out["micro_f1"] and out["ner_f1_no_misc"] == out["micro_f1_no_misc"]


def test_mean_over_runs_weights_draws(eltec):
    right = {"gold": ["b-per", "o"], "pred": ["b-per", "o"]}
    wrong = {"gold": ["b-per", "o"], "pred": ["o", "o"]}
    items = [
        {**right, "iteration": 0, "count": 3},  # run 0: 3 entities found out of 4 -> F1 6/7
        {**wrong, "iteration": 0, "count": 1},
        {**right, "iteration": 1, "count": 1},  # run 1: 1 out of 2 -> F1 2/3
        {**wrong, "iteration": 1, "count": 1},
    ]
    scores = [6 / 7, 2 / 3]
    result = eltec.IterationsF1("ner_f1", euroeval=False)(items)
    assert result["ner_f1"] == pytest.approx(sum(scores) / 2)
    assert result["ner_f1_stderr"] == pytest.approx(abs(scores[0] - scores[1]) / 2)
    assert eltec.ner_micro_f1([(i["gold"], i["pred"]) for i in items[:2] for _ in range(i["count"])]) == pytest.approx(
        6 / 7
    )


def test_custom_tasks_file_functions_are_picklable(eltec):
    # The bootstrap stderr sends the corpus-level functions to worker processes.
    assert sys.modules["eltec"] is eltec
    assert pickle.loads(pickle.dumps(eltec.ner_micro_f1)) is eltec.ner_micro_f1
    assert pickle.loads(pickle.dumps(eltec.CORPUS_FUNCTIONS["ner_f1"])).name == "ner_f1"
    assert Registry.create_custom_tasks_module(custom_tasks=str(ELTEC_PATH)) is eltec


def _ner_split(n: int, prefix: str) -> Dataset:
    tags = ["b-loc", "b-org", "b-per", "b-misc", "o"]
    return Dataset.from_dict(
        {
            "tokens": [[f"{prefix}{i}", "mot"] for i in range(n)],
            "labels": [[tags[i % len(tags)], "o"] for i in range(n)],
        }
    )


def test_val_runs(eltec):
    data = DatasetDict({"train": _ner_split(30, "train"), "val": _ner_split(7, "val"), "test": _ner_split(11, "test")})
    val_runs = eltec.euroeval_iterations(data)["test"]
    test_runs = eltec.euroeval_iterations(data, split="test")["test"]
    assert all(tokens[0].startswith("val") for tokens in val_runs["tokens"])
    assert all(sum(c for i, c in zip(val_runs["iteration"], val_runs["count"]) if i == it) == 7 for it in range(10))
    fewshots = {row["iteration"]: row["fewshot_tokens"] for row in test_runs}
    assert all(row["fewshot_tokens"] == fewshots[row["iteration"]] for row in val_runs)
    assert all(len(row["fewshot_tokens"]) == 8 for row in val_runs)
    assert [task.name for task in eltec.TASKS_TABLE] == ["eltec", "eltec_val"]
    assert eltec.TASKS_TABLE[1].hf_subset == "default"


def test_reasoning_models_get_euroeval_answer_budget(eltec):
    # EuroEval: 8192 new tokens in all for reasoning models; here the reasoning budget is separate.
    for config in eltec.TASKS_TABLE:
        assert config.generation_size == 128
        assert config.thinking_generation_size == 8192 - 5000
