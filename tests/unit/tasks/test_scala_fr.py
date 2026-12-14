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

"""Tests of the ScaLA-fr and AlloCiné tasks (community_tasks/scala_fr.py): EuroEval's runs, prompt, prediction and scores.

The expected values come from EuroEval 18.5.1 itself: its `load_data` and `extract_few_shot_examples`
on the synthetic dataset below, its prompt for the French linguistic-acceptability task, its
`extract_labels_from_generation` (text path), and sklearn's `matthews_corrcoef` and macro `f1_score`.
"""

import json
import pickle
import sys
from pathlib import Path

import pytest
from datasets import Dataset, DatasetDict

from lighteval.models.model_output import ModelResponse
from lighteval.tasks.registry import Registry


SCALA_PATH = Path(__file__).parents[3] / "community_tasks" / "scala_fr.py"


@pytest.fixture(scope="module")
def scala():
    return Registry.create_custom_tasks_module(custom_tasks=str(SCALA_PATH))


def _split(n: int, prefix: str) -> Dataset:
    # Every 7th text is too long (>= 512 characters) to be a few-shot example.
    return Dataset.from_dict(
        {
            "text": [f"{prefix}{i} " + "x" * (600 if i % 7 == 3 else i) for i in range(n)],
            "corruption_type": [None] * n,
            "label": ["correct" if (i * 5) % 3 else "incorrect" for i in range(n)],
        }
    )


SYNTHETIC = DatasetDict({"train": _split(40, "train"), "val": _split(8, "val"), "test": _split(16, "test")})

# EuroEval 18.5.1 on SYNTHETIC: few-shot examples (first word of their text) and draws per row index.
FEWSHOT = {
    0: [
        "train6",
        "train1",
        "train9",
        "train18",
        "train12",
        "train36",
        "train5",
        "train34",
        "train21",
        "train7",
        "train28",
        "train13",
    ],  # fmt: skip
    7: [
        "train21",
        "train0",
        "train39",
        "train26",
        "train12",
        "train9",
        "train4",
        "train2",
        "train11",
        "train34",
        "train27",
        "train7",
    ],  # fmt: skip
}
DRAWS = {
    0: {0: 1, 1: 1, 2: 5, 5: 3, 7: 1, 8: 1, 11: 2, 14: 2},
    7: {0: 1, 1: 2, 3: 2, 4: 1, 8: 1, 11: 2, 12: 1, 13: 2, 14: 2, 15: 2},
}


def test_runs_as_euroeval(scala):
    runs = scala.euroeval_iterations(SYNTHETIC)["test"]
    assert sorted(set(runs["iteration"])) == list(range(10))
    for iteration in (0, 7):
        rows = [row for row in runs if row["iteration"] == iteration]
        assert {row["index"]: row["count"] for row in rows} == DRAWS[iteration]
        assert all(row["text"].startswith(f"test{row['index']} ") for row in rows)
        assert [text.split()[0] for text in rows[0]["fewshot_texts"]] == FEWSHOT[iteration]
    size = len(SYNTHETIC["test"])
    assert all(sum(c for i, c in zip(runs["iteration"], runs["count"]) if i == it) == size for it in range(10))


def test_prompt(scala):
    row = {
        "iteration": 2,
        "index": 5,
        "count": 3,
        "text": "Il mange une pomme.",
        "label": "correct",
        "fewshot_texts": ["Il pomme mange.", "Elle dort."],
        "fewshot_labels": ["incorrect", "correct"],
    }
    doc = scala.scala_fr_prompt(row, "community|scala_fr")
    assert doc.query == (
        "Phrase: Il mange une pomme.\n\nDéterminez si la phrase est grammaticalement correcte ou non. "
        'Répondez par {"label": "oui"} ou {"label": "non"}, et rien d\'autre.'
    )
    assert doc.get_golds() == ['{"label": "oui"}']
    assert doc.specific == {"label": "correct", "iteration": 2, "index": 5, "count": 3, "fixed_fewshot_samples": True}
    assert [shot.get_golds()[0] for shot in doc.fewshot_samples] == ['{"label": "non"}', '{"label": "oui"}']
    assert doc.fewshot_samples[0].query.startswith("Phrase: Il pomme mange.\n\n")


def test_json_schema_is_euroeval_one(scala):
    assert scala.JSON_SCHEMA == {
        "type": "object",
        "properties": {"label": {"type": "string", "enum": ["oui", "non"]}},
        "required": ["label"],
        "additionalProperties": False,
    }


@pytest.mark.parametrize(
    "generation,expected",
    [
        ('{"label": "oui"}', "correct"),
        ('{"label": "non"}', "incorrect"),
        ("Oui.", "correct"),
        ("non, la phrase est fausse", "incorrect"),
        ("La réponse est \\boxed{non}", "incorrect"),
        ("je pense que oui", "correct"),
        ("nnoo", "incorrect"),
        ("", "correct"),
        ('{"label": "peut-être"}', "correct"),
        ('x {"label": "non"} puis {"label": "oui"}', "correct"),
        ("NON", "incorrect"),
        ("o", "correct"),
        ("ouinon", "correct"),
    ],
)
def test_prediction_as_euroeval(scala, generation, expected):
    assert scala.predict_label(generation) == expected


@pytest.mark.parametrize(
    "source,target,expected",
    [("je pense que oui", "oui", 13), ("nnoo", "non", 1001), ("", "oui", 3000), ("oui", "oui", 0)],
)
def test_weighted_edit_distance(scala, source, target, expected):
    assert scala.weighted_edit_distance(source, target, insertion=1000, deletion=1, substitution=1000) == expected


@pytest.mark.parametrize(
    "golds,preds,mcc,macro_f1",
    [
        (
            ["correct", "correct", "incorrect", "incorrect"],
            ["correct", "incorrect", "incorrect", "incorrect"],
            0.5773502691896258,
            0.7333333333333334,
        ),  # fmt: skip
        (["correct", "incorrect", "correct"], ["correct", "correct", "correct"], 0.0, 0.4),
        (["correct", "incorrect"], ["incorrect", "correct"], -1.0, 0.0),
    ],
)
def test_metrics_as_sklearn(scala, golds, preds, mcc, macro_f1):
    assert scala.matthews_corrcoef(golds, preds) == pytest.approx(mcc)
    assert scala.macro_f1(golds, preds) == pytest.approx(macro_f1)


def test_mean_over_runs_weights_draws(scala):
    row = {
        "text": "Elle dort.",
        "fewshot_texts": [],
        "fewshot_labels": [],
    }
    items = []
    for iteration, label, count, answer in [
        (0, "correct", 3, "oui"),
        (0, "incorrect", 1, "oui"),
        (0, "incorrect", 1, "non"),
        (1, "correct", 1, "oui"),
        (1, "incorrect", 1, "non"),
    ]:
        doc = scala.scala_fr_prompt(dict(row, iteration=iteration, index=0, count=count, label=label))
        response = ModelResponse(text=[json.dumps({"label": answer})])
        items.append(scala.ScalaPreparator().compute(doc=doc, model_response=response)["mcc"])
    result = scala.CORPUS_FUNCTIONS["mcc"](items)
    run_0 = scala.matthews_corrcoef(["correct"] * 3 + ["incorrect"] * 2, ["correct"] * 4 + ["incorrect"])
    assert result["mcc"] == pytest.approx((run_0 + 1.0) / 2)
    assert result["mcc_stderr"] == pytest.approx(abs(1.0 - run_0) / 2)


def test_task_and_metrics_are_picklable(scala):
    assert sys.modules["scala_fr"] is scala
    names = [task.name for task in scala.TASKS_TABLE]
    variants = ["v17_bare", "v18_json", "v18_bare", "v18_json_free", "v18_bare_free"]
    assert names == [
        f"{base}_{variant}{split}"
        for base in ("scala_fr", "allocine")
        for variant in variants
        for split in ("", "_val")
    ]
    tasks = dict(zip(names, scala.TASKS_TABLE))
    transform = pickle.loads(pickle.dumps(tasks["scala_fr_v18_json"].hf_dataset_transform))
    assert transform.func is scala.euroeval_iterations and transform.keywords["version"] == "v18"
    assert pickle.loads(pickle.dumps(scala.CORPUS_FUNCTIONS["macro_f1"])).name == "macro_f1"
    allocine = tasks["allocine_v17_bare"]
    assert pickle.loads(pickle.dumps(allocine.hf_dataset_transform)).keywords["spec"] == scala.ALLOCINE
    preparator = pickle.loads(pickle.dumps(allocine.metrics[0].sample_level_fn))
    assert (preparator.spec, preparator.fmt) == (scala.ALLOCINE, "bare")


def test_answer_format_variants(scala):
    """17.6 (bare label, 10 tokens), 18.5.1 (JSON, 50 tokens), and 18.5.1 with the other format or no constraint."""
    tasks = {task.name: task for task in scala.TASKS_TABLE}
    assert tasks["scala_fr_v17_bare"].generation_size == 10
    assert tasks["scala_fr_v17_bare"].generation_grammar == {"type": "regex", "value": "(oui|non)"}
    assert tasks["allocine_v18_bare"].generation_grammar == {"type": "regex", "value": "(négatif|positif)"}
    assert tasks["allocine_v18_bare"].generation_size == 50
    assert tasks["scala_fr_v18_json"].generation_grammar == {"type": "json", "value": scala.JSON_SCHEMA}
    assert tasks["scala_fr_v18_json_free"].generation_grammar is None
    assert tasks["allocine_v18_bare_free_val"].generation_grammar is None
    row = {
        "iteration": 0,
        "index": 1,
        "count": 1,
        "text": "Il mange une pomme.",
        "label": "correct",
        "fewshot_texts": ["Il pomme mange."],
        "fewshot_labels": ["incorrect"],
    }
    task = tasks["scala_fr_v17_bare"]
    doc = task.prompt_function(row, task.name)
    assert doc.query == (
        "Phrase: Il mange une pomme.\n\nDéterminez si la phrase est grammaticalement correcte ou non. "
        "Répondez par 'oui' ou 'non', et rien d'autre."
    )
    assert doc.get_golds() == ["oui"] and doc.fewshot_samples[0].get_golds() == ["non"]
    # A bare answer is read as such, not as JSON.
    assert scala.predict_label("non", fmt="bare") == "incorrect"
    assert scala.predict_label("Oui, elle est correcte.", fmt="bare") == "correct"


# EuroEval 17.6 on SYNTHETIC: few-shot examples (first word of their text), drawn among all the train
# texts, long ones included (from EuroEval 17.6's `extract_few_shot_examples`, run with `datasets`).
FEWSHOT_V17 = {
    0: [
        "train18",
        "train4",
        "train36",
        "train21",
        "train33",
        "train6",
        "train34",
        "train1",
        "train30",
        "train5",
        "train26",
        "train28",
    ],  # fmt: skip
    7: [
        "train0",
        "train12",
        "train18",
        "train26",
        "train15",
        "train21",
        "train34",
        "train10",
        "train37",
        "train38",
        "train39",
        "train2",
    ],  # fmt: skip
}


def test_runs_as_euroeval_17_6(scala):
    runs = scala.euroeval_iterations(SYNTHETIC, version="v17")["test"]
    v18_runs = scala.euroeval_iterations(SYNTHETIC)["test"]
    for iteration in (0, 7):
        rows = [row for row in runs if row["iteration"] == iteration]
        assert {row["index"]: row["count"] for row in rows} == DRAWS[iteration]  # the same bootstrap as 18.5.1
        assert [text.split()[0] for text in rows[0]["fewshot_texts"]] == FEWSHOT_V17[iteration]
    assert runs["text"] == v18_runs["text"]


def test_allocine_prompt(scala):
    row = {
        "iteration": 0,
        "index": 1,
        "count": 1,
        "text": "Un film magnifique.\nÀ voir !",
        "label": "positive",
        "fewshot_texts": ["Ennuyeux."],
        "fewshot_labels": ["negative"],
    }
    doc = scala.classification_prompt(row, "community|allocine", scala.ALLOCINE)
    assert doc.query == (
        "Document: Un film magnifique. À voir !\n\nClassez le sentiment dans le document. "
        'Répondez par {"label": "négatif"} ou {"label": "positif"}, et rien d\'autre.'
    )
    assert doc.get_golds() == ['{"label": "positif"}']
    assert [shot.get_golds()[0] for shot in doc.fewshot_samples] == ['{"label": "négatif"}']
    assert scala.ALLOCINE.json_schema["properties"]["label"]["enum"] == ["négatif", "positif"]


@pytest.mark.parametrize(
    "generation,expected",
    [
        ('{"label": "positif"}', "positive"),
        ('{"label": "négatif"}', "negative"),
        ("Positif.", "positive"),
        ("négatif, clairement", "negative"),
        ("", "negative"),
    ],
)
def test_allocine_prediction(scala, generation, expected):
    assert scala.predict_label(generation, scala.ALLOCINE) == expected


def test_allocine_fewshots_alternate_labels(scala):
    split = Dataset.from_dict(
        {"text": [f"avis{i}" for i in range(30)], "label": ["positive" if i % 3 else "negative" for i in range(30)]}
    )
    runs = scala.euroeval_iterations(DatasetDict({"train": split, "val": split, "test": split}), scala.ALLOCINE)
    labels = runs["test"][0]["fewshot_labels"]
    assert len(labels) == 12 and labels.count("positive") == labels.count("negative") == 6


def test_val_runs_evaluate_the_val_split_with_the_same_fewshots(scala):
    test_runs = scala.euroeval_iterations(SYNTHETIC)["test"]
    val_runs = scala.euroeval_iterations(SYNTHETIC, split="val")["test"]
    assert all(text.startswith("val") for text in val_runs["text"])
    assert all(sum(c for i, c in zip(val_runs["iteration"], val_runs["count"]) if i == it) == 8 for it in range(10))
    # The train split is bootstrapped first: the few-shot examples do not depend on the evaluated split.
    fewshots = {row["iteration"]: row["fewshot_texts"] for row in test_runs}
    assert all(row["fewshot_texts"] == fewshots[row["iteration"]] for row in val_runs)
    for task in scala.TASKS_TABLE:
        split = "val" if task.name.endswith("_val") else "test"
        assert pickle.loads(pickle.dumps(task.hf_dataset_transform)).keywords["split"] == split
