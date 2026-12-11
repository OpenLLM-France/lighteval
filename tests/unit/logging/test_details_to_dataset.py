# MIT License

# Copyright (c) 2024 The HuggingFace Team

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

import pyarrow as pa
import pytest
from datasets import Dataset

from lighteval.logging import evaluation_tracker
from lighteval.logging.evaluation_tracker import details_to_dataset


ROWS = [
    {"doc": {"query": f"q{i}"}, "text": [f"answer {i}"] * 2, "extra": None if i < 5 else f"x{i}"} for i in range(12)
]


def test_details_built_directly():
    assert details_to_dataset(ROWS).to_list() == Dataset.from_list(ROWS).to_list()


def test_details_built_in_chunks_on_offset_overflow(monkeypatch):
    from_list = Dataset.from_list

    def overflowing_from_list(rows, *args, **kwargs):
        if len(rows) > 4:
            raise pa.ArrowInvalid("offset overflow while concatenating arrays")
        return from_list(rows, *args, **kwargs)

    monkeypatch.setattr(evaluation_tracker.Dataset, "from_list", staticmethod(overflowing_from_list))
    dataset = details_to_dataset(ROWS, chunk_size=4)
    # The first chunk has only null `extra` values: the chunks' types are aligned when concatenated.
    assert dataset.to_list() == from_list(ROWS).to_list()
    with pytest.raises(pa.ArrowInvalid):
        details_to_dataset(ROWS[:5], chunk_size=5)
