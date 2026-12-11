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

"""A task's `generation_grammar` constrains vLLM generations through structured outputs."""

import sys
import types
from types import SimpleNamespace

import pytest

import lighteval.models.vllm.vllm_model as vllm_model
from lighteval.models.model_input import GenerationParameters


class FakeStructuredOutputsParams:
    def __init__(self, json=None, regex=None):
        self.json, self.regex = json, regex


class FakeSamplingParams:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
        self.temperature = kwargs.get("temperature", 0)
        self.structured_outputs = None


class FakeLLM:
    def __init__(self):
        self.calls = []

    def generate(self, prompts, sampling_params, use_tqdm=True):
        self.calls.append((prompts, sampling_params))
        return [f"out{i}" for i in range(len(prompts))]


@pytest.fixture
def fake_vllm(monkeypatch):
    package = types.ModuleType("vllm")
    module = types.ModuleType("vllm.sampling_params")
    module.StructuredOutputsParams = FakeStructuredOutputsParams
    package.sampling_params = module
    monkeypatch.setitem(sys.modules, "vllm", package)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", module)
    monkeypatch.setattr(vllm_model, "SamplingParams", FakeSamplingParams, raising=False)
    monkeypatch.setattr(vllm_model, "TokensPrompt", lambda prompt_token_ids: prompt_token_ids, raising=False)


def _model():
    model = vllm_model.VLLMModel.__new__(vllm_model.VLLMModel)
    model.config = SimpleNamespace(generation_parameters=GenerationParameters())
    model.data_parallel_size = 1
    model.model = FakeLLM()
    return model


# Without vLLM, `VLLMModel` is a placeholder that cannot be instantiated.
requires_vllm_model = pytest.mark.skipif(
    getattr(vllm_model.VLLMModel, "is_dummy", False), reason="vLLM is not available"
)

SCHEMA = {"type": "object", "properties": {"a": {"type": "array"}}}


@pytest.mark.parametrize(
    "grammar, field, value",
    [
        ({"type": "json", "value": SCHEMA}, "json", SCHEMA),
        (SimpleNamespace(type="json_schema", value=SCHEMA), "json", SCHEMA),
        ({"type": "regex", "value": "[ab]+"}, "regex", "[ab]+"),
    ],
)
def test_structured_outputs_from_grammar(fake_vllm, grammar, field, value):
    assert getattr(vllm_model._structured_outputs(grammar), field) == value


@requires_vllm_model
def test_no_grammar_no_structured_outputs(fake_vllm):
    assert vllm_model._structured_outputs(None) is None
    model = _model()
    model._generate([[1], [2]], max_new_tokens=8, stop_tokens=[], grammars=[None, None])
    _, params = model.model.calls[0]
    assert not isinstance(params, list) and params.structured_outputs is None


@requires_vllm_model
def test_one_sampling_params_per_request_with_grammars(fake_vllm):
    model = _model()
    model._generate([[1], [2]], max_new_tokens=8, stop_tokens=[], grammars=[{"type": "json", "value": SCHEMA}, None])
    prompts, params = model.model.calls[0]
    assert prompts == [[1], [2]]
    assert [p.max_tokens for p in params] == [8, 8]
    assert params[0].structured_outputs.json == SCHEMA and params[1].structured_outputs is None


def test_unsupported_grammar(fake_vllm):
    with pytest.raises(ValueError):
        vllm_model._structured_outputs({"type": "ebnf", "value": "x"})
