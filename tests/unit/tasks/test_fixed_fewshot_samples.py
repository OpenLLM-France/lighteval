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

"""A prompt function can choose the few-shot examples of each sample itself."""

import pytest

from lighteval.tasks.lighteval_task import LightevalTask, LightevalTaskConfig
from lighteval.tasks.requests import Doc


def _doc(query, fewshot=None):
    doc = Doc(query=query, choices=["x"], gold_index=0)
    if fewshot is not None:
        doc.fewshot_samples = [Doc(query=q, choices=["x"], gold_index=0) for q in fewshot]
        doc.specific = {"fixed_fewshot_samples": True}
    return doc


def _task(num_fewshots, docs):
    config = LightevalTaskConfig(
        name="fixed_fewshot",
        prompt_function=lambda line, task_name: None,
        hf_repo="unused",
        hf_subset="default",
        metrics=[],
        evaluation_splits=["test"],
        num_fewshots=num_fewshots,
    )
    task = LightevalTask(config)
    task._docs = docs
    return task


def test_fixed_fewshot_samples_are_kept():
    docs = _task(2, [_doc("a", ["a1", "a2"]), _doc("b", ["b1", "b2"])]).get_docs()
    assert {doc.query: [f.query for f in doc.fewshot_samples] for doc in docs} == {
        "a": ["a1", "a2"],
        "b": ["b1", "b2"],
    }


def test_fixed_fewshot_samples_count_must_match():
    with pytest.raises(ValueError, match="use 2 in the task string"):
        _task(8, [_doc("a", ["a1", "a2"])]).get_docs()


def test_other_docs_still_use_the_sampler():
    docs = _task(0, [_doc("a")]).get_docs()
    assert docs[0].fewshot_samples == []
