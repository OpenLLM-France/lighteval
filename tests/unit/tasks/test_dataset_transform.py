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

"""A task can transform its dataset once loaded (`hf_dataset_transform`), after `hf_filter`."""

from datasets import Dataset, DatasetDict

import lighteval.tasks.lighteval_task as lighteval_task
from lighteval.tasks.lighteval_task import LightevalTask, LightevalTaskConfig


def _double(dataset: DatasetDict) -> DatasetDict:
    return DatasetDict({"test": dataset["train"].map(lambda row: {"x": row["x"] * 2})})


def test_transform_applies_after_filter(monkeypatch):
    loaded = DatasetDict({"train": Dataset.from_dict({"x": [1, 2, 3, 4]})})
    monkeypatch.setattr(lighteval_task, "load_dataset", lambda **kwargs: loaded)
    config = LightevalTaskConfig(
        name="transformed",
        prompt_function=lambda line, task_name: None,
        hf_repo="unused",
        hf_subset="default",
        metrics=[],
        hf_filter=lambda row: row["x"] % 2 == 0,
        hf_dataset_transform=_double,
        evaluation_splits=["test"],
    )
    dataset = LightevalTask.download_dataset_worker(LightevalTask(config))
    assert list(dataset) == ["test"]
    assert dataset["test"]["x"] == [4, 8]
