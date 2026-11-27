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

import sys
from types import SimpleNamespace

import pytest

from lighteval.metrics.utils import llm_as_judge
from lighteval.metrics.utils.llm_as_judge import JudgeLM, VllmBackendOptions


def _judge(**options):
    return JudgeLM(
        model="judge",
        templates=lambda **kwargs: [],
        process_judge_response=lambda text: text,
        judge_backend="vllm",
        backend_options=options,
    )


def test_vllm_options_default_to_historical_behaviour():
    options = _judge().backend_options
    assert options == VllmBackendOptions(temperature=0.8, top_p=0.95, seed=None, dtype="float16")
    assert not options.share_engine


def test_vllm_options_accept_an_instance():
    options = VllmBackendOptions(share_engine=True)
    judge = JudgeLM(
        model="judge",
        templates=lambda **kwargs: [],
        process_judge_response=lambda text: text,
        judge_backend="vllm",
        backend_options=options,
    )
    assert judge.backend_options is options


def test_unknown_vllm_option_is_rejected():
    with pytest.raises(TypeError):
        _judge(temprature=0.0)


@pytest.mark.parametrize(
    ("rendered", "output", "expected"),
    [
        ("<|im_start|>assistant\n<think>\n", "trace</think>\n{}", "<think>trace</think>\n{}"),
        ("<|im_start|>assistant\n<think>\n\n</think>\n\n", "{}", "{}"),
        ("<|im_start|>assistant\n", "{}", "{}"),
        ("[INST]q[/INST][THINK]", "trace[/THINK]{}", "[THINK]trace[/THINK]{}"),
    ],
)
def test_reopen_reasoning(rendered, output, expected):
    assert llm_as_judge._reopen_reasoning(rendered, output) == expected


def test_engine_kwargs_from_environment(monkeypatch):
    monkeypatch.setenv("LIGHTEVAL_JUDGE_GPU_MEM_UTIL", "0.9")
    monkeypatch.setenv("LIGHTEVAL_JUDGE_VLLM_KWARGS", '{"quantization": "fp8"}')
    kwargs = llm_as_judge._vllm_engine_kwargs("judge", VllmBackendOptions(dtype="auto"))
    assert kwargs["gpu_memory_utilization"] == 0.9
    assert kwargs["quantization"] == "fp8"
    assert kwargs["dtype"] == "auto"


def _engine(recommended):
    defaults = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0} | recommended
    defaults |= {"repetition_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0}
    return SimpleNamespace(
        get_default_sampling_params=lambda: SimpleNamespace(**defaults),
        llm_engine=SimpleNamespace(model_config=SimpleNamespace(get_diff_sampling_param=lambda: recommended)),
    )


@pytest.mark.parametrize(
    ("recommended", "temperature", "expected"),
    [
        ({"temperature": 0.6, "top_p": 0.95}, None, 0.6),  # reasoning judge: its recommendation
        ({}, None, 0.0),  # no recommendation: greedy, not vLLM's 1.0
        ({}, 0.3, 0.3),  # explicit temperature wins
    ],
)
def test_judge_sampling_temperature(monkeypatch, recommended, temperature, expected):
    sampling = SimpleNamespace(from_optional=lambda **kwargs: kwargs)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=sampling))
    options = VllmBackendOptions(temperature=temperature, top_p=None, seed=0)
    params = llm_as_judge._vllm_judge_sampling_params(_engine(recommended), 64, options)
    assert params["temperature"] == expected


@pytest.mark.parametrize("raw", ["{quantization: fp8}", '["fp8"]'])
def test_bad_engine_kwargs_fail_when_the_judge_is_built(monkeypatch, raw):
    monkeypatch.setenv("LIGHTEVAL_JUDGE_VLLM_KWARGS", raw)
    with pytest.raises(ValueError, match="LIGHTEVAL_JUDGE_VLLM_KWARGS"):
        _judge()
