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

from lighteval.metrics.metrics import Metrics
from lighteval.models.thinking import thinking_answer_budget
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc


def _doc(thinking_generation_size):
    return Doc(query="q", choices=[""], gold_index=0, thinking_generation_size=thinking_generation_size)


def test_thinking_answer_budget():
    # Thinking model: the task's own answer budget replaces generation_size.
    assert thinking_answer_budget(_doc(3192), 128, True) == 3192
    # Not set by the task, not a thinking model, or overridden by the user: unchanged.
    assert thinking_answer_budget(_doc(None), 128, True) == 128
    assert thinking_answer_budget(_doc(3192), 128, False) == 128
    assert thinking_answer_budget(_doc(3192), 64, True, overridden=True) == 64


def _config(**kwargs):
    return LightevalTaskConfig(
        name="t",
        prompt_function=lambda line, task_name: None,
        hf_repo="r",
        hf_subset="default",
        metrics=[Metrics.exact_match],
        generation_size=128,
        **kwargs,
    )


def test_task_hash_unchanged_when_thinking_generation_size_is_not_set():
    lite = _config().__str__(lite=True)
    assert "thinking_generation_size" not in lite
    assert "thinking_generation_size" in _config(thinking_generation_size=3192).__str__(lite=True)
