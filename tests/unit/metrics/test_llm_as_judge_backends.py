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
from unittest.mock import Mock

import pytest

from lighteval.metrics.utils import llm_as_judge
from lighteval.metrics.utils.llm_as_judge import JudgeLM


def _messages(question, **kwargs):
    return [{"role": "user", "content": question}]


def _batch(judge, questions=("first", "second")):
    return judge.evaluate_answer_batch(
        questions=list(questions),
        answers=["answer"] * len(questions),
        options=[None] * len(questions),
        golds=["gold"] * len(questions),
    )


def test_shared_vllm_engine_reloads_after_another_model(monkeypatch):
    engines = []

    class Engine:
        def __init__(self, **kwargs):
            self.model = kwargs["model"]
            self.alive = True
            self.llm_engine = SimpleNamespace(engine_core=SimpleNamespace(shutdown=self.shutdown))
            engines.append(self)

        def shutdown(self):
            self.alive = False

        def get_tokenizer(self):
            return SimpleNamespace(apply_chat_template=lambda *args, **kwargs: "prompt")

        def generate(self, prompts, **kwargs):
            assert self.alive, "Attempted to use an evicted engine"
            return [SimpleNamespace(outputs=[SimpleNamespace(text=self.model)]) for _ in prompts]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=Engine, SamplingParams=lambda **kwargs: kwargs))
    monkeypatch.setattr(llm_as_judge, "raise_if_package_not_available", lambda *args: None)
    monkeypatch.setattr(llm_as_judge, "_SHARED_VLLM_ENGINES", {})
    for name in ("LIGHTEVAL_JUDGE_VLLM_KWARGS", "LIGHTEVAL_JUDGE_MAX_MODEL_LEN", "LIGHTEVAL_JUDGE_GPU_MEM_UTIL"):
        monkeypatch.delenv(name, raising=False)

    def make_judge(model):
        return JudgeLM(model, _messages, str, "vllm", backend_options={"share_engine": True})

    a, same_model, b = make_judge("a"), make_judge("a"), make_judge("b")
    assert _batch(a)[0] == ["a", "a"]
    assert _batch(same_model)[0] == ["a", "a"]
    assert len(engines) == 1
    assert _batch(b)[0] == ["b", "b"]
    assert not engines[0].alive
    assert _batch(a)[0] == ["a", "a"]
    assert _batch(same_model)[0] == ["a", "a"]
    assert len(engines) == 3
    assert a.pipe is same_model.pipe
    assert not engines[1].alive


def test_unshared_vllm_engine_is_shut_down_after_its_batch(monkeypatch, caplog):
    engines = []

    class Engine:
        def __init__(self, **kwargs):
            self.alive = True
            self.llm_engine = SimpleNamespace(engine_core=SimpleNamespace(shutdown=self.shutdown))
            engines.append(self)

        def shutdown(self):
            self.alive = False

        def get_tokenizer(self):
            return SimpleNamespace(apply_chat_template=lambda *args, **kwargs: "prompt")

        def generate(self, prompts, **kwargs):
            return [SimpleNamespace(outputs=[SimpleNamespace(text="verdict")]) for _ in prompts]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=Engine, SamplingParams=lambda **kwargs: kwargs))
    monkeypatch.setattr(llm_as_judge, "raise_if_package_not_available", lambda *args: None)
    monkeypatch.setattr(llm_as_judge, "_SHARED_VLLM_ENGINES", {})
    # Options meant for litellm are ignored by the vllm judge, as they were before.
    judge = JudgeLM("a", _messages, str, "vllm", backend_options={"concurrent_requests": 5})
    assert "concurrent_requests" in caplog.text
    assert _batch(judge)[0] == ["verdict", "verdict"]
    assert judge.pipe is None and not engines[0].alive


def test_vllm_judge_renders_prompts_with_the_engine_tokenizer(monkeypatch):
    rendered = []

    class Engine:
        def __init__(self, **kwargs):
            self.tokenizer_name = kwargs.get("tokenizer", kwargs["model"])
            self.llm_engine = SimpleNamespace(engine_core=SimpleNamespace(shutdown=lambda: None))

        def get_tokenizer(self):
            return SimpleNamespace(apply_chat_template=lambda *args, **kwargs: f"<{self.tokenizer_name}>")

        def generate(self, prompts, **kwargs):
            rendered.extend(prompts)
            return [SimpleNamespace(outputs=[SimpleNamespace(text="verdict")]) for _ in prompts]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=Engine, SamplingParams=lambda **kwargs: kwargs))
    monkeypatch.setattr(llm_as_judge, "raise_if_package_not_available", lambda *args: None)
    monkeypatch.setattr(llm_as_judge, "_SHARED_VLLM_ENGINES", {})
    monkeypatch.setenv("LIGHTEVAL_JUDGE_VLLM_KWARGS", '{"tokenizer": "judge-tokenizer"}')
    _batch(JudgeLM("judge-weights", _messages, str, "vllm"))
    assert rendered == ["<judge-tokenizer>", "<judge-tokenizer>"]


@pytest.mark.parametrize("questions", [("first",), ("first", "second"), ()])
def test_transformers_batch_keeps_one_verdict_per_chat(questions):
    judge = JudgeLM("judge", _messages, lambda text: "parsed " + text, "transformers")
    judge.pipe = Mock(
        side_effect=lambda chats: [
            [{"generated_text": chat + [{"role": "assistant", "content": chat[0]["content"]}]}] for chat in chats
        ]
    )
    scores, prompts, responses = _batch(judge, questions)
    assert responses == list(questions)
    assert scores == ["parsed " + question for question in questions]
    assert prompts == [_messages(question) for question in questions]
    if not questions:
        judge.pipe.assert_not_called()


def test_transformers_single_answer_still_returns_text():
    judge = JudgeLM("judge", _messages, lambda text: "parsed " + text, "transformers")
    judge.pipe = Mock(return_value=[{"generated_text": [{"role": "assistant", "content": "verdict"}]}])
    assert judge.evaluate_answer("question", "answer") == ("parsed verdict", _messages("question"), "verdict")


def test_transformers_puts_back_a_reasoning_tag_opened_by_the_template():
    judge = JudgeLM("judge", _messages, str, "transformers")
    judge.pipe = Mock(return_value=[[{"generated_text": [{"role": "assistant", "content": "cut trace {draft}"}]}]])
    judge.pipe.tokenizer = SimpleNamespace(apply_chat_template=lambda *args, **kwargs: "<|assistant|>\n<think>\n")
    assert _batch(judge, ("question",))[2] == ["<think>cut trace {draft}"]


@pytest.mark.parametrize("explicit_endpoint", [True, False])
def test_litellm_forwards_endpoint_and_key_without_overriding_defaults(monkeypatch, explicit_endpoint):
    completion = Mock(
        return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="verdict"))])
    )
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=completion))
    monkeypatch.setattr(llm_as_judge, "raise_if_package_not_available", lambda *args: None)
    judge = JudgeLM(
        "openai/judge",
        _messages,
        str,
        "litellm",
        url="http://judge.invalid/v1" if explicit_endpoint else None,
        api_key="test-key" if explicit_endpoint else None,
        backend_options={"caching": False},
    )
    assert _batch(judge, ("question",))[0] == ["verdict"]
    kwargs = completion.call_args.kwargs
    if explicit_endpoint:
        assert kwargs["api_base"] == "http://judge.invalid/v1"
        assert kwargs["api_key"] == "test-key"
    else:
        assert "api_base" not in kwargs
        assert "api_key" not in kwargs


@pytest.mark.parametrize("share_engine", [False, True])
def test_release_engine_shuts_down_an_engine_driven_directly(monkeypatch, share_engine):
    """Judges that call self.pipe themselves (e.g. WildGuard) free it with release_engine()."""
    engines = []

    class Engine:
        def __init__(self, **kwargs):
            self.alive = True
            self.llm_engine = SimpleNamespace(engine_core=SimpleNamespace(shutdown=self.shutdown))
            engines.append(self)

        def shutdown(self):
            self.alive = False

        def get_tokenizer(self):
            return SimpleNamespace()

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=Engine, SamplingParams=lambda **kwargs: kwargs))
    monkeypatch.setattr(llm_as_judge, "raise_if_package_not_available", lambda *args: None)
    monkeypatch.setattr(llm_as_judge, "_SHARED_VLLM_ENGINES", {})
    judge = JudgeLM(
        "a", _messages, str, "vllm", backend_options={"temperature": 0.0, "top_p": 1.0, "share_engine": share_engine}
    )
    judge._JudgeLM__lazy_load_client()
    judge.release_engine()
    if share_engine:  # kept for the other judges
        assert judge.pipe is engines[0] and engines[0].alive
    else:
        assert judge.pipe is None and not engines[0].alive
    judge.release_engine()  # nothing loaded: no-op
