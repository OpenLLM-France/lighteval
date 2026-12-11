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

"""Tests of the FQuAD and OrangeSum tasks (community_tasks/fquad_orange_sum.py).

The expected scores follow Hugging Face's `squad_v2` metric (as used by EuroEval for FQuAD) and
sacrebleu's chrF++ (EuroEval's OrangeSum metric).
"""

import pickle
import sys
from pathlib import Path

import pytest
from datasets import Dataset, DatasetDict

from lighteval.models.model_output import ModelResponse
from lighteval.tasks.registry import Registry


PATH = Path(__file__).parents[3] / "community_tasks" / "fquad_orange_sum.py"


@pytest.fixture(scope="module")
def fos():
    return Registry.create_custom_tasks_module(custom_tasks=str(PATH))


def _fquad_split(n: int, prefix: str) -> Dataset:
    # Every 5th paragraph is too long (>= 512 characters) to be a few-shot example; paragraphs repeat by pairs.
    return Dataset.from_dict(
        {
            "id": [f"{prefix}{i}" for i in range(n)],
            "context": [f"{prefix} paragraphe {i // 2}. " + "x" * (600 if (i // 2) % 5 == 4 else 1) for i in range(n)],
            "question": [f"Question {i} ?\n" for i in range(n)],
            "answers": [{"answer_start": [0], "text": [f"réponse {i}", f"rép {i}"]} for i in range(n)],
        }
    )


def test_fquad_runs_and_fewshots(fos):
    data = DatasetDict(
        {"train": _fquad_split(40, "train"), "val": _fquad_split(6, "val"), "test": _fquad_split(12, "test")}
    )
    runs = fos.euroeval_iterations(data, "fquad")["test"]
    assert sorted(set(runs["iteration"])) == list(range(10))
    assert all(sum(c for i, c in zip(runs["iteration"], runs["count"]) if i == it) == 12 for it in range(10))
    for row in runs:
        assert len(row["fewshot_text"]) == 4
        assert len(set(row["fewshot_text"])) == 4  # distinct paragraphs
        assert all(len(text) < 512 for text in row["fewshot_text"])


def test_fquad_prompt(fos):
    row = {
        "iteration": 0,
        "index": 3,
        "count": 2,
        "id": "q3",
        "text": "Paris est la capitale.\nElle compte deux millions d'habitants.",
        "question": "Quelle ville ?\n",
        "answers": ["Paris", "paris"],
        "fewshot_id": ["q1"],
        "fewshot_text": ["Le roi est mort."],
        "fewshot_question": ["Qui est mort ?"],
        "fewshot_answers": [["Le roi\nde France", "roi"]],
    }
    doc = fos.euroeval_text_prompt(row, "community|fquad", task="fquad")
    assert doc.query == (
        "Texte: Paris est la capitale. Elle compte deux millions d'habitants.\n\n"
        "Répondez à la question suivante sur le texte ci-dessus en 3 mots maximum.\n\nQuestion: Quelle ville ?"
    )
    assert doc.fewshot_samples[0].get_golds() == ["Le roi de France"]
    assert doc.specific["answers"] == ["Paris", "paris"] and doc.specific["fixed_fewshot_samples"]


def test_orange_sum_prompt(fos):
    row = {
        "iteration": 0,
        "index": 0,
        "count": 1,
        "id": "0",
        "text": "Premier paragraphe.\n\n\nSecond paragraphe.\n",
        "question": "",
        "answers": ["Résumé."],
        "fewshot_id": ["5"],
        "fewshot_text": ["Article."],
        "fewshot_question": [""],
        "fewshot_answers": [["Un\n\nrésumé. "]],
    }
    doc = fos.euroeval_text_prompt(row, "community|orange_sum", task="orange_sum")
    assert doc.query == "Document: Premier paragraphe.\nSecond paragraphe.\n\nRédigez un résumé du document ci-dessus."
    assert doc.fewshot_samples[0].get_golds() == ["Un\nrésumé."]


@pytest.mark.parametrize(
    "answers,prediction,f1,em",
    [
        (["Première Guerre mondiale"], "la Première Guerre mondiale.", 0.8571428571428571, 0.0),
        (["Première Guerre mondiale"], "PREMIÈRE guerre mondiale !", 1.0, 1.0),
        (["the king", "roi"], "king", 1.0, 1.0),  # English articles are removed, as in squad_v2
        (["1789"], "", 0.0, 0.0),
        (["Paris"], "Lyon", 0.0, 0.0),
    ],
)
def test_squad_scores(fos, answers, prediction, f1, em):
    scores = fos.squad_scores(answers, prediction)
    assert scores["f1"] == pytest.approx(f1)
    assert scores["em"] == em


def test_chrf_scores(fos):
    assert fos.chrf_scores("Le chat dort.", "Le chat dort.") == {
        "chrf3pp": pytest.approx(1.0),
        "chrf4pp": pytest.approx(1.0),
    }
    scores = fos.chrf_scores("Le chat dort sur le canapé.", "Un chien dort.")
    assert 0 < scores["chrf4pp"] < 1 and 0 < scores["chrf3pp"] < 1


def _items(fos, task, cases):
    prep = fos.TextPreparator(task)
    items = []
    for iteration, sample_id, count, answers, prediction in cases:
        row = {
            "iteration": iteration,
            "index": 0,
            "count": count,
            "id": sample_id,
            "text": "t",
            "question": "q",
            "answers": answers,
            "fewshot_id": [],
            "fewshot_text": [],
            "fewshot_question": [],
            "fewshot_answers": [],
        }
        doc = fos.euroeval_text_prompt(row, task=task)
        items.append(prep.compute(doc=doc, model_response=ModelResponse(text=[prediction])))
    return items


def test_fquad_counts_each_question_once_per_run(fos):
    cases = [(0, "a", 3, ["Paris"], "Paris"), (0, "b", 1, ["Lyon"], "Nice"), (1, "a", 1, ["Paris"], "Paris")]
    items = [item["f1"] for item in _items(fos, "fquad", cases)]
    result = fos.IterationsMean("f1", weighted=False)(items)
    assert result["f1"] == pytest.approx((0.5 + 1.0) / 2)
    assert result["f1_stderr"] == pytest.approx(0.25)


def test_orange_sum_weights_draws(fos):
    cases = [(0, "0", 3, ["Le chat dort."], "Le chat dort."), (0, "1", 1, ["Le chat dort."], "")]
    items = [item["chrf3pp"] for item in _items(fos, "orange_sum", cases)]
    assert fos.IterationsMean("chrf3pp", weighted=True)(items)["chrf3pp"] == pytest.approx(0.75)


def test_tasks_are_picklable(fos):
    assert sys.modules["fquad_orange_sum"] is fos
    assert [task.name for task in fos.TASKS_TABLE] == ["fquad", "orange_sum", "fquad_val", "orange_sum_val"]
    for task in fos.TASKS_TABLE:
        split = "val" if task.name.endswith("_val") else "test"
        assert pickle.loads(pickle.dumps(task.hf_dataset_transform)).keywords == {
            "task": task.name.removesuffix("_val"),
            "split": split,
        }
        assert pickle.loads(pickle.dumps(task.metrics[0].sample_level_fn)).task == task.name.removesuffix("_val")


def test_fquad_val_runs(fos):
    data = DatasetDict(
        {"train": _fquad_split(40, "train"), "val": _fquad_split(6, "val"), "test": _fquad_split(12, "test")}
    )
    runs = fos.euroeval_iterations(data, "fquad", split="val")["test"]
    assert all(row_id.startswith("val") for row_id in runs["id"])
    assert all(sum(c for i, c in zip(runs["iteration"], runs["count"]) if i == it) == 6 for it in range(10))


def test_reasoning_models_get_euroeval_answer_budget(fos):
    # EuroEval: 8192 new tokens in all for reasoning models; here the reasoning budget is separate.
    for config in fos.TASKS_TABLE:
        assert config.generation_size in (32, 256)
        assert config.thinking_generation_size == 8192 - 5000
