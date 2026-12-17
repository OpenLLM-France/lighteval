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

"""Repetition-loop detection, and early stopping of a reasoning that loops.

A thinking model sometimes falls into a loop during its reasoning (the same paragraph repeated
until the thinking budget is exhausted). Such a reasoning almost never recovers, and generating it
to the end of a large budget wastes most of the evaluation time. The reasoning phase of
`lighteval.models.thinking.two_phase_generate` therefore checks the reasoning every
``interval`` tokens with the `ends_in_loop` heuristic, and closes it (like a reasoning that hit its
budget) once ``confirmations`` consecutive checks detect a loop. Requiring several consecutive
detections avoids cutting a reasoning that briefly repeats itself and then moves on.

The same heuristic backs the reported ``loop_rate`` / ``thinking_loop_rate`` metrics, so stopping
and reporting agree on what a loop is.
"""

from dataclasses import dataclass
from typing import Callable, Optional


# The text ends in a loop when its last W characters (W in 40/80/160/320) recur at least 3 times
# within its last 3000 characters. End-anchored and literal, so it is a lower bound (it misses
# paraphrased loops).
LOOP_TAIL_CHARS = 3000
_LOOP_WINDOWS = (40, 80, 160, 320)
_LOOP_MIN_REPEATS = 3
_LOOP_MIN_CHARS = 500

DEFAULT_LOOP_STOP_INTERVAL = 1000
DEFAULT_LOOP_STOP_CONFIRMATIONS = 3
DEFAULT_LOOP_STOP_CHUNK_SIZE = 4000


def ends_in_loop(text: str) -> bool:
    """Whether ``text`` ends in a literal repetition loop (see the module docstring)."""
    tail = text[-LOOP_TAIL_CHARS:]
    if len(tail) < _LOOP_MIN_CHARS:
        return False
    return any(tail.count(tail[-w:]) >= _LOOP_MIN_REPEATS for w in _LOOP_WINDOWS)


@dataclass(frozen=True)
class LoopStopConfig:
    """When to stop a looping reasoning.

    Attributes:
        interval: number of reasoning tokens between two loop checks.
        confirmations: number of consecutive positive checks that stop the reasoning.
        chunk_size: backends without native support (Transformers, SGLang) generate the reasoning in
            chunks of this many tokens and run the checks due inside each chunk once it is generated.
            Larger chunks re-read less context but let a loop run up to one chunk longer.
    """

    interval: int = DEFAULT_LOOP_STOP_INTERVAL
    confirmations: int = DEFAULT_LOOP_STOP_CONFIRMATIONS
    chunk_size: int = DEFAULT_LOOP_STOP_CHUNK_SIZE

    @classmethod
    def from_generation_parameters(cls, generation_parameters) -> Optional["LoopStopConfig"]:
        """Build the config from ``GenerationParameters`` (None when loop stopping is disabled)."""
        interval = generation_parameters.loop_stop_interval
        if interval is None:
            interval = DEFAULT_LOOP_STOP_INTERVAL
        if interval == 0:
            return None
        return cls(
            interval=interval,
            confirmations=generation_parameters.loop_stop_confirmations or DEFAULT_LOOP_STOP_CONFIRMATIONS,
            chunk_size=generation_parameters.loop_stop_chunk_size or DEFAULT_LOOP_STOP_CHUNK_SIZE,
        )


class LoopMonitor:
    """Tracks the loop checks of one generation.

    Call `update` whenever the generation has grown: it runs every check that is due (one per
    ``interval`` tokens) and returns the position of the check that confirmed a loop, or None.
    """

    def __init__(self, config: LoopStopConfig):
        self.config = config
        self.next_check = config.interval
        self.consecutive = 0

    def update(self, num_tokens: int, text_at: Callable[[int], str]) -> Optional[int]:
        """Run the checks due up to ``num_tokens`` generated tokens.

        ``text_at(k)`` returns the generated text up to token ``k`` (at least its last
        ``LOOP_TAIL_CHARS`` characters). Returns the position ``k`` of the check that reached
        ``confirmations`` consecutive detections, or None.
        """
        while num_tokens >= self.next_check:
            k = self.next_check
            self.next_check += self.config.interval
            self.consecutive = self.consecutive + 1 if ends_in_loop(text_at(k)) else 0
            if self.consecutive >= self.config.confirmations:
                return k
        return None
