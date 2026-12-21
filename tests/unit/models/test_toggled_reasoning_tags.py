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

"""Reasoning toggled through the chat template with dedicated tag tokens (Apertus ``<|inner_prefix|>``)."""

import pytest

from lighteval.models.thinking import (
    ThinkingGenSample,
    detect_thinking_model,
    resolve_reasoning_spec,
    resolve_reasoning_tags,
    two_phase_generate,
)
from lighteval.utils.utils import remove_reasoning_tags, split_reasoning


class _ApertusLikeTokenizer:
    """Mimics Apertus v1.5: non-special reasoning tokens, reasoning off unless enable_thinking=True."""

    chat_template = "apertus"
    all_special_tokens = ["</s>", "<|assistant_end|>"]
    VOCAB = {"<|inner_prefix|>": 32, "<|inner_suffix|>": 33, "<|assistant_start|>": 67, "<|assistant_end|>": 68}

    def get_vocab(self):
        return dict(self.VOCAB)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=None, **_):
        deliberation = "enabled" if enable_thinking else "disabled"
        return f"<|developer_start|>Deliberation: {deliberation}<|user_start|>q<|assistant_start|>"

    def encode(self, text, add_special_tokens=False):
        return [self.VOCAB[text]] if text in self.VOCAB else [ord(c) for c in text]


class _NoToggleTokenizer(_ApertusLikeTokenizer):
    """Ships the same tokens but its template ignores enable_thinking (e.g. a non-reasoning sibling)."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=None, **_):
        return "<|user_start|>q<|assistant_start|>"


def test_tags_resolved_to_the_model_pair():
    assert resolve_reasoning_tags(_ApertusLikeTokenizer()) == ("<|inner_prefix|>", "<|inner_suffix|>")


@pytest.mark.parametrize(
    "enable_thinking, kwargs, expected",
    [
        (None, None, False),  # off by default: the tokens alone do not make it a thinking model
        (False, None, False),
        (True, None, True),
        (None, {"enable_thinking": True}, True),
        (True, {"enable_thinking": False}, False),  # chat_template_kwargs take precedence
    ],
)
def test_thinking_follows_the_template_toggle(enable_thinking, kwargs, expected):
    assert detect_thinking_model(_ApertusLikeTokenizer(), True, enable_thinking, kwargs) is expected


def test_no_toggle_means_no_thinking():
    assert detect_thinking_model(_NoToggleTokenizer(), True, True, None) is False


def test_no_chat_template_means_no_thinking():
    assert detect_thinking_model(_ApertusLikeTokenizer(), False, True, None) is False


def test_reasoning_spec_stops_on_the_end_token_id():
    spec = resolve_reasoning_spec(_ApertusLikeTokenizer())
    assert spec.stop_token_ids == [33]
    assert spec.between_ids == [33]
    assert spec.text_delimiter == "<|inner_suffix|>"


def test_two_phase_answer_is_split_from_the_reasoning():
    """Phase 1 stops on <|inner_suffix|> (stripped by vLLM), which is re-appended once before phase 2."""
    tok = _ApertusLikeTokenizer()
    spec = resolve_reasoning_spec(tok)
    seen = []

    def generate_fn(inputs, max_new_tokens, stop_strings, stop_token_ids, num_samples):
        seen.append(list(inputs[0]))
        if len(seen) == 1:
            return [[ThinkingGenSample(text="<|inner_prefix|>Let me think.", token_ids=[32, 1, 2])]]
        return [[ThinkingGenSample(text="Paris", token_ids=[3, 68], ended_at_eos=True)]]

    [response] = two_phase_generate(
        inputs=[[0]],
        context=["q"],
        thinking_budget=100,
        answer_budget=10,
        num_samples=1,
        generate_fn=generate_fn,
        close_tag_ids=spec.between_ids,
        end_tag=spec.text_delimiter,
        stop_thinking_token_ids=spec.stop_token_ids,
        stop_thinking_strings=spec.stop_strings,
        trailing_strip_ids=spec.trailing_strip_ids,
        trailing_strip_text=spec.trailing_strip_text,
    )
    assert seen[1] == [0, 32, 1, 2, 33]  # the answer context holds the end tag exactly once
    text = response.text[0]
    assert remove_reasoning_tags(text) == "Paris"
    assert split_reasoning(text) == ("<|inner_prefix|>Let me think.", "Paris")
