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

"""Tests for the early stopping of looping reasoning (lighteval.models.loop_stop)."""

from types import SimpleNamespace

import pytest

from lighteval.metrics.metrics_sample import GenerationTruncated
from lighteval.models.loop_stop import LoopMonitor, LoopStopConfig, ends_in_loop
from lighteval.models.model_input import GenerationParameters
from lighteval.models.model_output import ModelResponse
from lighteval.models.thinking import ThinkingGenSample, chunked_loop_stop_generate, two_phase_generate


# --- A fake model ----------------------------------------------------------------------------------
# Token ids are words. A prompt is [kind, 0, 0, 0, 0]; the generation continues from whatever follows
# the 5 prompt tokens, so resubmitting "prompt + tokens so far" continues the same stream.
PROMPT_LEN = 5
LOOP, UNIQUE, CLOSES, LATE_LOOP = 0, 1, 2, 3
CLOSE_AT = 2500  # CLOSES emits the end tag after this many tokens
LATE_LOOP_START = 6000
END_TAG_ID = -1


def _token(kind: int, position: int) -> int:
    if kind == LOOP or (kind == LATE_LOOP and position >= LATE_LOOP_START):
        return 1000 + position % 12  # a 12-word cycle
    return 10_000 + position  # never repeats


def decode(ids: list[int]) -> str:
    return " ".join(f"w{t}" for t in ids if t != END_TAG_ID) + (" " if ids else "")


class FakeBackend:
    def __init__(self):
        self.calls = []

    def generate_fn(self, inputs, max_new_tokens, stop_strings, stop_token_ids, num_samples):
        self.calls.append((len(inputs), max_new_tokens, num_samples))
        out = []
        for prompt in inputs:
            kind, start = prompt[0], len(prompt) - PROMPT_LEN
            samples = []
            for _ in range(num_samples):
                ids, closed = [], False
                for pos in range(start, start + max_new_tokens):
                    if kind == CLOSES and pos == CLOSE_AT:
                        closed = True
                        break
                    ids.append(_token(kind, pos))
                samples.append(ThinkingGenSample(text=decode(ids), token_ids=ids, hit_max_tokens=not closed))
            out.append(samples)
        return out


def _prompt(kind):
    return [kind] + [0] * (PROMPT_LEN - 1)


CONFIG = LoopStopConfig(interval=1000, confirmations=3, chunk_size=4000)


# --- Heuristic and monitor ---------------------------------------------------------------------------
def test_ends_in_loop():
    assert ends_in_loop("The same sentence again and again. " * 100)
    assert not ends_in_loop(decode(list(range(10_000, 11_000))))
    assert not ends_in_loop("short " * 50)  # under 500 characters


def test_monitor_needs_consecutive_detections():
    monitor = LoopMonitor(LoopStopConfig(interval=10, confirmations=3))
    answers = iter([True, True, False, True, True, True])
    texts = {True: "loop loop loop loop. " * 100, False: decode(list(range(10_000, 11_000)))}
    current = {}

    def text_at(_k):
        current["v"] = next(answers)
        return texts[current["v"]]

    # The non-loop check at 30 resets the count: the third consecutive detection is at 60.
    assert monitor.update(59, text_at) is None
    assert monitor.update(60, text_at) == 60


def test_config_from_generation_parameters():
    assert LoopStopConfig.from_generation_parameters(GenerationParameters()) == LoopStopConfig()
    assert LoopStopConfig.from_generation_parameters(GenerationParameters(loop_stop_interval=0)) is None
    custom = GenerationParameters(loop_stop_interval=500, loop_stop_confirmations=4, loop_stop_chunk_size=2000)
    assert LoopStopConfig.from_generation_parameters(custom) == LoopStopConfig(500, 4, 2000)


def test_loop_stop_parameters_not_sent_to_backends():
    params = GenerationParameters(thinking_budget=100, loop_stop_interval=500, loop_stop_confirmations=2)
    for key in ("thinking_budget", "loop_stop_interval", "loop_stop_confirmations", "loop_stop_chunk_size"):
        assert key not in params.to_vllm_dict()
        assert key not in params.to_vllm_openai_dict()


# --- Chunked fallback --------------------------------------------------------------------------------
def test_chunked_stops_loops_and_keeps_the_rest():
    backend = FakeBackend()
    prompts = [_prompt(LOOP), _prompt(UNIQUE), _prompt(CLOSES), _prompt(LATE_LOOP)]
    budget = 16_000
    out = chunked_loop_stop_generate(prompts, budget, ["</think>"], [], 1, CONFIG, backend.generate_fn, decode)
    loop, unique, closes, late = (row[0] for row in out)

    # The loop is confirmed at the 3rd check (3000 tokens), inside the first 4000-token chunk.
    assert loop.loop_stopped and len(loop.token_ids) == 4000
    # A reasoning that never loops runs to the budget, and the continuation is exact.
    assert not unique.loop_stopped and unique.token_ids == [_token(UNIQUE, p) for p in range(budget)]
    # A reasoning that closes is never cut, even though it closed inside a chunk.
    assert not closes.loop_stopped and len(closes.token_ids) == CLOSE_AT and not closes.hit_max_tokens
    # A late loop (from 6000) is stopped after three detections at 7000, 8000, 9000: end of chunk 12000.
    assert late.loop_stopped and len(late.token_ids) == 12_000
    assert late.token_ids[:6000] == [_token(UNIQUE, p) for p in range(6000)]


def test_chunked_with_several_samples():
    backend = FakeBackend()
    out = chunked_loop_stop_generate([_prompt(UNIQUE)], 9000, ["</think>"], [], 2, CONFIG, backend.generate_fn, decode)
    assert len(out[0]) == 2
    assert all(len(s.token_ids) == 9000 and not s.loop_stopped for s in out[0])
    # First call draws 2 samples per prompt; continuations are single-sample, last one sized to budget.
    assert backend.calls[0] == (1, 4000, 2)
    assert backend.calls[-1] == (2, 1000, 1)


# --- Two-phase integration ---------------------------------------------------------------------------
def test_two_phase_flags_loop_stopped_reasoning():
    def native(inputs, budget, stop_strings, stop_ids, n, loop_stop):
        assert loop_stop == CONFIG
        return [
            [ThinkingGenSample(text="loop " * 10, token_ids=[1] * 10, loop_stopped=True, hit_max_tokens=False)],
            [ThinkingGenSample(text="ok", token_ids=[2], hit_max_tokens=False)],
        ]

    def answer_fn(inputs, budget, stop_strings, stop_ids, n):
        return [[ThinkingGenSample(text=" answer", token_ids=[9])] for _ in inputs]

    responses = two_phase_generate(
        inputs=[[0], [0]],
        context=["a", "b"],
        thinking_budget=1000,
        answer_budget=10,
        num_samples=1,
        generate_fn=answer_fn,
        close_tag_ids=[7],
        loop_stop=CONFIG,
        loop_stop_generate_fn=native,
    )
    assert responses[0].reasoning_truncated == [True] and responses[0].reasoning_loop_stopped == [True]
    assert responses[1].reasoning_truncated == [False] and responses[1].reasoning_loop_stopped == [False]
    # A stopped reasoning is closed and answered like a reasoning that hit its budget.
    assert responses[0].text[0].endswith("</think> answer")
    metric = GenerationTruncated(attribute="reasoning_loop_stopped")
    assert metric.compute(responses[0], doc=None) == 1.0
    assert metric.compute(ModelResponse(text=["x"]), doc=None) == 0.0


def test_two_phase_without_loop_stop_is_unchanged():
    calls = []

    def generate_fn(inputs, budget, stop_strings, stop_ids, n):
        calls.append(budget)
        return [[ThinkingGenSample(text="r", token_ids=[1])] for _ in inputs]

    responses = two_phase_generate(
        inputs=[[0]],
        context=["a"],
        thinking_budget=50,
        answer_budget=5,
        num_samples=1,
        generate_fn=generate_fn,
        close_tag_ids=[7],
        loop_stop=None,
    )
    assert calls == [50, 5]
    assert responses[0].reasoning_loop_stopped == [False]


# --- vLLM step loop with a fake engine -----------------------------------------------------------------
class FakeEngine:
    """Emits DELTA outputs one token per step, like vLLM's offline engine (only what is used)."""

    def __init__(self, streams):
        self.streams = streams  # kind -> (token generator, length, finish_reason)
        self.requests = {}
        self.aborted = []

    def has_unfinished_requests(self):
        return bool(self.requests)

    def add_request(self, request_id, prompt, params):
        kind = prompt["prompt_token_ids"][0]
        self.requests[request_id] = {"kind": kind, "pos": 0, "params": params}

    def abort_request(self, request_ids, *args):
        for rid in request_ids:
            self.requests.pop(rid, None)
            self.aborted.append(rid)

    def step(self):
        outputs = []
        for rid, req in list(self.requests.items()):
            length, finish_reason = self.streams[req["kind"]]
            token = _token(req["kind"], req["pos"])
            req["pos"] += 1
            finished = req["pos"] >= min(length, req["params"].max_tokens)
            if finished:
                del self.requests[rid]
                reason = finish_reason if req["pos"] >= length else "length"
            completion = SimpleNamespace(
                text=f"w{token} ",
                token_ids=[token],
                finish_reason=reason if finished else None,
                stop_reason="</think>" if finished and reason == "stop" else None,
            )
            outputs.append(SimpleNamespace(request_id=rid, outputs=[completion], finished=finished))
        return outputs


def test_vllm_step_loop_with_fake_engine():
    vllm = pytest.importorskip("vllm")
    from lighteval.models.vllm.vllm_model import generate_with_loop_stop

    engine = FakeEngine({LOOP: (10**9, "length"), UNIQUE: (10**9, "length"), CLOSES: (CLOSE_AT, "stop")})
    llm = SimpleNamespace(llm_engine=engine)
    params = vllm.SamplingParams(max_tokens=8000, temperature=0)
    out = generate_with_loop_stop(llm, [_prompt(LOOP), _prompt(UNIQUE), _prompt(CLOSES)], params, CONFIG, False)
    loop, unique, closes = (row[0] for row in out)
    assert loop.loop_stopped and len(loop.token_ids) == 3000  # stopped right at the 3rd check
    assert not unique.loop_stopped and unique.hit_max_tokens and len(unique.token_ids) == 8000
    assert not closes.loop_stopped and not closes.hit_max_tokens and len(closes.token_ids) == CLOSE_AT
    assert not closes.ended_at_eos  # stopped on the end tag, not EOS
    assert len(engine.aborted) == 1 and not engine.requests


@pytest.mark.parametrize(
    "finish_reason, stop_reason, expected",
    [
        ("stop", None, True),  # primary EOS
        ("stop", 1, True),  # another eos_token_id of generation_config.json (e.g. Luciole </s>)
        ("stop", 263, False),  # our own stop token id (reasoning end tag)
        ("stop", "</think>", False),  # our own stop string
        ("length", None, False),  # out of budget
    ],
)
def test_ended_at_eos_counts_secondary_eos_ids(finish_reason, stop_reason, expected):
    pytest.importorskip("vllm")
    from lighteval.models.vllm.vllm_model import _ended_at_eos

    assert _ended_at_eos(finish_reason, stop_reason, frozenset({263})) is expected
