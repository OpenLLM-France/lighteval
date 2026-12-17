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

"""Tests of the HellaSwag-fr formulations on EuroEval's questions (community_tasks/hellaswag_fr.py)."""

import json
from pathlib import Path

import pytest
from datasets import Dataset, DatasetDict

from lighteval.models.model_output import ModelResponse
from lighteval.tasks.registry import Registry


HELLASWAG_FR_PATH = Path(__file__).parents[3] / "community_tasks" / "hellaswag_fr.py"
LINE = {
    "ctx_a": "Une femme court sur une piste.",
    "ctx_b": "elle",
    "endings": ["chante.", "saute une haie.", "dort.", "nage."],
    "label": "1",
}


@pytest.fixture(scope="module")
def hs():
    return Registry.create_custom_tasks_module(custom_tasks=str(HELLASWAG_FR_PATH))


def test_task_names(hs):
    assert [task.name for task in hs.TASKS_TABLE] == [
        "hellaswag_fr_ee_cf",
        "hellaswag_fr_ee_hybrid",
        "hellaswag_fr_ee_mcf",
        "hellaswag_fr_ee_gen",
    ]


def test_euroeval_rows_file(hs):
    rows = json.loads(hs.ROWS_FILE.read_text())
    assert (len(rows["train"]), len(rows["val"]), len(rows["test"])) == (1024, 256, 2048)
    assert not set(rows["train"]) & set(rows["test"])


def test_euroeval_splits(hs, monkeypatch, tmp_path):
    rows_file = tmp_path / "rows.json"
    rows_file.write_text(json.dumps({"train": [2, 0], "val": [], "test": [3, 1]}))
    monkeypatch.setattr(hs, "ROWS_FILE", rows_file)
    validation = Dataset.from_dict({"ctx": ["c0", "c1", "c2", "c3"]})
    splits = hs.euroeval_splits(DatasetDict({"validation": validation}))
    assert splits["train"]["ctx"] == ["c2", "c0"]
    assert splits["test"]["ctx"] == ["c3", "c1"]


def test_generative_prompt(hs):
    doc = hs.generative_prompt(LINE, "hellaswag_fr_ee_gen")
    assert doc.query.endswith(" D. nage.\nAnswer with the letter of the correct option (A, B, C, or D).")
    assert "Réponse:" not in doc.query
    assert doc.choices == ["A", "B", "C", "D"]
    assert doc.get_golds() == ["B"]  # few-shot examples answer with the letter
    assert doc.specific["options"] == LINE["endings"]


def test_mcf_and_gen_show_the_same_options(hs):
    mcf = next(task for task in hs.TASKS_TABLE if task.name == "hellaswag_fr_ee_mcf").prompt_function(LINE, "t")
    gen = hs.generative_prompt(LINE, "t")
    assert mcf.query.rstrip().removesuffix("Réponse:").rstrip() == gen.query.rsplit("\n", 1)[0]


@pytest.mark.parametrize(
    "text, score",
    [("B", 1.0), ("B. saute une haie.", 1.0), ("La réponse est B", 1.0), ("C", 0.0), ("saute une haie.", 1.0)],
)
def test_letter_match(hs, text, score):
    doc = hs.generative_prompt(LINE, "t")
    assert hs.LetterMatch().compute(ModelResponse(text=[text]), doc) == score
