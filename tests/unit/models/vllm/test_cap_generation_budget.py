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

"""A generation budget that alone fills the context is capped so that the prompts still fit."""

from lighteval.models.vllm.vllm_model import cap_generation_budget


def test_budget_filling_the_context_is_capped():
    # 16k new tokens on an 8k model: what is left after the longest prompt.
    assert cap_generation_budget(16384, 8192, [200, 300]) == 8192 - 300
    assert cap_generation_budget(8192, 8192, [100]) == 8092


def test_smaller_budget_is_unchanged():
    # The context truncation handles these cases, as before.
    assert cap_generation_budget(2048, 8192, [7000]) == 2048
    assert cap_generation_budget(8191, 8192, [100]) == 8191


def test_nothing_to_cap():
    assert cap_generation_budget(None, 8192, [100]) is None
    assert cap_generation_budget(16384, None, [100]) == 16384
    # A prompt that alone fills the context cannot be helped by capping the generation.
    assert cap_generation_budget(16384, 8192, [9000]) == 16384
