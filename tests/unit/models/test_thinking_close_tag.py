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

"""The reasoning end tag is present exactly once in the answer-phase context of two-phase generation."""

import pytest

from lighteval.models.thinking import ThinkingGenSample, two_phase_generate


# Toy vocabulary where "</think>" is several ordinary tokens, and the model may merge its last
# character with the following line breaks (as Olmo-3 does: "</" "think" ">\n\n").
VOCAB = {1: "</", 2: "think", 3: ">", 4: ">\n\n", 5: "R", 6: "A"}
CLOSE_TAG_IDS = [1, 2, 3]  # standard encoding of "</think>"
PROMPT = [0]


def decode(ids: list[int]) -> str:
    return "".join(VOCAB.get(i, "?") for i in ids)


def _answer_context(phase1: ThinkingGenSample) -> list[int]:
    """Run two-phase generation and return the input given to the answer phase."""
    seen = []

    def generate_fn(inputs, budget, stop_strings, stop_ids, n):
        seen.append([list(x) for x in inputs])
        if len(seen) == 1:
            return [[phase1] for _ in inputs]
        return [[ThinkingGenSample(text="A", token_ids=[6])] for _ in inputs]

    two_phase_generate(
        inputs=[PROMPT],
        context=["q"],
        thinking_budget=100,
        answer_budget=10,
        num_samples=1,
        generate_fn=generate_fn,
        close_tag_ids=CLOSE_TAG_IDS,
        decode_fn=decode,
    )
    assert len(seen) == 2
    return seen[1][0]


@pytest.mark.parametrize(
    "phase1_ids, expected",
    [
        # The model closed with its own tokenization: kept as is, nothing appended.
        ([5, 1, 2, 4], [5, 1, 2, 4]),
        # The model closed with the standard tokenization: present once.
        ([5, 1, 2, 3], [5, 1, 2, 3]),
        # The reasoning hit its budget without closing: the tag is appended.
        ([5, 5, 5], [5, 5, 5, 1, 2, 3]),
    ],
)
def test_end_tag_present_once_in_answer_context(phase1_ids, expected):
    # vLLM strips the stop string from the text but keeps its tokens in token_ids.
    sample = ThinkingGenSample(text="R" * phase1_ids.count(5), token_ids=phase1_ids)
    context = _answer_context(sample)
    assert context == PROMPT + expected
    assert decode(context).count("</think>") == 1


def test_stored_text_has_one_end_tag():
    sample = ThinkingGenSample(text="R", token_ids=[5, 1, 2, 4])
    seen = []

    def generate_fn(inputs, budget, stop_strings, stop_ids, n):
        seen.append(inputs)
        if len(seen) == 1:
            return [[sample]]
        return [[ThinkingGenSample(text="A", token_ids=[6])]]

    (response,) = two_phase_generate(
        inputs=[PROMPT],
        context=["q"],
        thinking_budget=100,
        answer_budget=10,
        num_samples=1,
        generate_fn=generate_fn,
        close_tag_ids=CLOSE_TAG_IDS,
        decode_fn=decode,
    )
    assert response.text == ["R</think>A"]
    assert decode(response.output_tokens[0]).count("</think>") == 1


# Toy vocabulary where "[/THINK]" is one special token (id 9), which the model sometimes writes as
# plain text instead (as Ministral does: "[" "/" "TH" "INK" "]\n").
SPECIAL_VOCAB = {9: "[/THINK]", 10: "[", 11: "/", 12: "TH", 13: "INK", 14: "]\n", 5: "R", 6: "A"}


def _special_answer_context(phase1_ids: list[int]) -> list[int]:
    seen = []

    def generate_fn(inputs, budget, stop_strings, stop_ids, n):
        seen.append([list(x) for x in inputs])
        if len(seen) == 1:
            return [[ThinkingGenSample(text="R", token_ids=phase1_ids)] for _ in inputs]
        return [[ThinkingGenSample(text="A", token_ids=[6])] for _ in inputs]

    two_phase_generate(
        inputs=[PROMPT],
        context=["q"],
        thinking_budget=100,
        answer_budget=10,
        num_samples=1,
        generate_fn=generate_fn,
        close_tag_ids=[9],
        end_tag="[/THINK]",
        stop_thinking_token_ids=[9],
        decode_fn=lambda ids: "".join(SPECIAL_VOCAB.get(i, "?") for i in ids),
    )
    return seen[1][0]


@pytest.mark.parametrize(
    "phase1_ids, expected",
    [
        # The model closed with the special token: present once.
        ([5, 9], [5, 9]),
        # The model wrote the tag as plain text (more tokens than the special one): kept as is.
        ([5, 10, 11, 12, 13, 14], [5, 10, 11, 12, 13, 14]),
        # The reasoning hit its budget without closing: the special token is appended.
        ([5, 5], [5, 5, 9]),
    ],
)
def test_special_end_tag_present_once_in_answer_context(phase1_ids, expected):
    context = _special_answer_context(phase1_ids)
    assert context == PROMPT + expected
    assert "".join(SPECIAL_VOCAB.get(i, "?") for i in context).count("[/THINK]") == 1
