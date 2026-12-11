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
"""Tests of the EuroEval INCLUDE-fr task (community_tasks/include_euroeval.py): prompt, runs and scores.

The prompts, few-shot examples and bootstrap resamples were also checked identical to those of
EuroEval's own code (17.6.0 and 18.5.1) on the real dataset, which is private and not used here.
"""

import json
from pathlib import Path

import pytest
from datasets import Dataset, DatasetDict

from lighteval.models.model_output import ModelResponse
from lighteval.tasks.registry import Registry


INCLUDE_EUROEVAL_PATH = Path(__file__).parents[3] / "community_tasks" / "include_euroeval.py"
TEXT = "Quelle planète est rouge ?\nChoix:\na. Mercure\nb. Mars\nc. Jupiter\nd. Vénus"


@pytest.fixture(scope="module")
def ie():
    return Registry.create_custom_tasks_module(custom_tasks=str(INCLUDE_EUROEVAL_PATH))


def _row(iteration=3, count=2):
    return {
        "iteration": iteration,
        "index": 7,
        "count": count,
        "text": TEXT,
        "label": "b",
        "fewshot_texts": ["Capitale de la France ?\nChoix:\na. Paris\nb. Lyon\nc. Nice\nd. Lille"],
        "fewshot_labels": ["a"],
    }


def test_prompt_v17(ie):
    doc = ie.include_euroeval_prompt(_row(), "include_euroeval_fr_v17", version="v17")
    assert doc.query == (
        "Question: Quelle planète est rouge ? Choix: a. Mercure b. Mars c. Jupiter d. Vénus\n\n"
        "Répondez à la question ci-dessus par 'a', 'b', 'c' ou 'd', et rien d'autre."
    )
    assert doc.choices == ["b"]
    assert (doc.specific["iteration"], doc.specific["count"], doc.specific["fixed_fewshot_samples"]) == (3, 2, True)
    assert [shot.choices[0] for shot in doc.fewshot_samples] == ["a"]
    assert doc.fewshot_samples[0].query.startswith("Question: Capitale de la France ? Choix: a. Paris b. Lyon")


def test_prompt_v18(ie):
    doc = ie.include_euroeval_prompt(_row(), "include_euroeval_fr_v18", version="v18")
    assert doc.query.endswith(
        'par {"label": "a"}, {"label": "b"}, {"label": "c"} ou {"label": "d"}, et rien d\'autre.'
    )
    assert json.loads(doc.choices[0]) == {"label": "b"}


@pytest.mark.parametrize(
    "generation, version, expected",
    [
        ("b", "v17", "b"),
        ("B", "v17", "b"),
        ("c) Jupiter", "v17", "c"),
        ('{"label": "d"}', "v18", "d"),
        ('Je pense {"label": "a"} puis {"label": "c"}', "v18", "c"),
        ("\\boxed{a}", "v17", "a"),
    ],
)
def test_predict_label(ie, generation, version, expected):
    assert ie.predict_label(generation, ["a", "b", "c", "d"], version) == expected


def test_iterations_and_scores(ie):
    train = [
        {"text": f"Q{i}\nChoix:\na. x\nb. y\nc. z\nd. w", "label": "abcd"[i % 4], "subject": "s"} for i in range(8)
    ]
    test = [
        {"text": f"T{i}\nChoix:\na. x\nb. y\nc. z\nd. w", "label": "abcd"[i % 4], "subject": "s"} for i in range(6)
    ]
    dataset = DatasetDict(
        {name: Dataset.from_list(rows) for name, rows in (("train", train), ("val", test[:3]), ("test", test))}
    )
    runs = ie.euroeval_iterations(dataset, version="v17", split="test")["test"]
    assert sorted(set(runs["iteration"])) == list(range(10))
    for iteration in range(10):
        rows = [row for row in runs if row["iteration"] == iteration]
        assert sum(row["count"] for row in rows) == len(test)  # a bootstrap resample of the test split
        assert len(rows[0]["fewshot_labels"]) == 5
    val_runs = ie.euroeval_iterations(dataset, version="v17", split="val")["test"]
    assert set(val_runs["text"]) <= {row["text"] for row in test[:3]}

    task = next(task for task in ie.TASKS_TABLE if task.name == "include_euroeval_fr_v17")
    metric = task.metrics[0]
    items = []
    for row in runs:
        doc = ie.include_euroeval_prompt(row, task.name, version="v17")
        pred = row["label"] if row["iteration"] % 2 == 0 else "a"
        items.append(metric.sample_level_fn.compute(doc=doc, model_response=ModelResponse(text=[pred]))["accuracy"])
    scores = metric.corpus_level_fn["accuracy"](items)
    expected = []
    for iteration in range(10):
        rows = [item for item in items if item["iteration"] == iteration]
        expected.append(sum(item["count"] * (item["gold"] == item["pred"]) for item in rows) / len(test))
    assert scores["accuracy"] == pytest.approx(sum(expected) / 10)


def test_hellaswag_tasks(ie):
    tasks = {task.name: task for task in ie.TASKS_TABLE}
    task = tasks["hellaswag_euroeval_fr_v17_val"]
    assert (task.hf_repo, task.hf_revision) == ie.DATASETS["hellaswag_euroeval_fr"]
    assert tasks["include_euroeval_fr_v18"].hf_repo == "EuroEval/include-fr-mini"
    assert len(tasks) == 10


def test_multiloko_tasks_without_val_split(ie):
    tasks = {task.name: task for task in ie.TASKS_TABLE}
    assert "multiloko_euroeval_fr_v18" in tasks and "multiloko_euroeval_fr_v18_val" not in tasks
    split = Dataset.from_dict(
        {"text": [f"q{i} Choix: a. x b. y c. z d. w" for i in range(20)], "label": list("abcd") * 5}
    )
    runs = ie.euroeval_iterations(DatasetDict({"train": split, "test": split}), "v18", "test")["test"]
    assert sorted(set(runs["iteration"])) == list(range(10))
    assert all(sum(c for i, c in zip(runs["iteration"], runs["count"]) if i == it) == 20 for it in range(10))
