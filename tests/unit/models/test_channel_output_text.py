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

"""Single-phase outputs of channel models (e.g. Olala): the channel names must not leak into the answer."""

import pytest

from lighteval.models.thinking import THINK_END_TAG, channel_output_text, channel_reasoning_ids


class ChannelTokenizer:
    """A toy tokenizer with harmony channel tokens: one id per word, special tokens skipped when decoding."""

    SPECIAL = ["<|channel_start|>", "<|channel_end|>", "<|content|>"]

    def __init__(self):
        self.vocab = {tok: i for i, tok in enumerate(self.SPECIAL)}

    def get_vocab(self):
        return self.vocab

    def _id(self, word):
        return self.vocab.setdefault(word, len(self.vocab))

    def encode(self, text, add_special_tokens=False):
        ids = []
        for word in text.split(" "):
            ids.append(self._id(word))
        return ids

    def ids(self, *pieces):
        """Ids of special tokens and words, in order."""
        return [self._id(piece) for piece in pieces]

    def decode(self, ids, skip_special_tokens=True):
        inverse = {i: tok for tok, i in self.vocab.items()}
        words = [inverse[i] for i in ids if not (skip_special_tokens and inverse[i] in self.SPECIAL)]
        return " ".join(words)


@pytest.fixture
def tok():
    return ChannelTokenizer()


@pytest.fixture
def channel_ids(tok):
    ids = channel_reasoning_ids(tok)
    assert ids is not None
    return ids


def test_answer_channel_opened_by_the_model(tok, channel_ids):
    # The prompt leaves <|channel_start|> open: the output starts with the channel name.
    ids = tok.ids("final", "<|content|>", "C", "<|channel_end|>")
    assert tok.decode(ids) == "final C"  # what a plain decode gives (the bug)
    assert channel_output_text(ids, tok, channel_ids) == "C"


def test_full_channels_with_reasoning(tok, channel_ids):
    ids = tok.ids(
        "<|channel_start|>", "analysis", "<|content|>", "think", "more", "<|channel_end|>",
        "<|channel_start|>", "final", "<|content|>", "B", "<|channel_end|>",
    )  # fmt: skip
    assert channel_output_text(ids, tok, channel_ids) == "think more" + THINK_END_TAG + "B"


def test_unclosed_final_channel(tok, channel_ids):
    ids = tok.ids("<|channel_start|>", "final", "<|content|>", "A", "Mars")
    assert channel_output_text(ids, tok, channel_ids) == "A Mars"


def test_no_channel_structure(tok, channel_ids):
    assert channel_output_text(tok.ids("A", "Mars"), tok, channel_ids) is None
