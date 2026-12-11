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

"""Backend-agnostic support for thinking (reasoning) models.

Reasoning models emit a private reasoning trace between ``<think>`` and ``</think>`` before
their answer. If the whole generation shares a single token budget, a long reasoning trace
truncates the answer. To avoid that, the generative backends generate in **two phases**:

1. the reasoning, with its own ``thinking_budget`` (stopping at ``</think>``), and
2. the answer, with the task's ``generation_size`` / ``max_new_tokens`` budget,

so ``generation_size`` counts only the answer *after* ``</think>``.

This module holds the parts that do not depend on any one backend: detecting whether a model
reasons (`detect_thinking_model`) and orchestrating the two phases (`two_phase_generate`). Each
backend only supplies a small ``generate_fn`` primitive that runs one batch of generation and
returns normalized samples; the orchestration and recombination live here.
"""

import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

from lighteval.models.loop_stop import LOOP_TAIL_CHARS, LoopMonitor, LoopStopConfig
from lighteval.models.model_output import ModelResponse


logger = logging.getLogger(__name__)


# Default reasoning tags, used to split reasoning from the answer when the model does not declare
# its own as special tokens. DeepSeek-R1, Qwen3, ... emit these as plain strings in the template.
THINK_START_TAG = "<think>"
THINK_END_TAG = "</think>"

# Reasoning tag pairs that some model families ship as dedicated vocabulary tokens, whether or not
# they are flagged "special". Their presence in the vocab is a reliable "this is a reasoning model"
# signal, because such tokens only ship with reasoning checkpoints. Currently: Mistral/Magistral/
# Ministral reasoning models (``[THINK]``/``[/THINK]``, tekken control tokens from 2507+ releases).
# NB: these should NOT be flagged *special*, or ``skip_special_tokens`` (on by default in every
# backend) strips them from the decoded text and breaks the two-phase stop/split (see
# `reasoning_tags_are_special`).
DECLARED_REASONING_TAG_PAIRS: list[tuple[str, str]] = [("[THINK]", "[/THINK]")]

# Reasoning tag pairs shipped as dedicated tokens by models whose reasoning is switched on and off
# through the chat template. Unlike `DECLARED_REASONING_TAG_PAIRS`, their presence is NOT a sign that
# the model reasons: they also ship with non-reasoning checkpoints, and reasoning checkpoints may have it
# off by default. They only tell how the model delimits its reasoning; whether it reasons is decided by
# rendering the chat template (see `detect_thinking_model`). Currently: Apertus (``<|inner_prefix|>``/
# ``<|inner_suffix|>``, reasoning enabled with ``enable_thinking=True``, which writes "Deliberation:
# enabled" in the prompt).
TOGGLED_REASONING_TAG_PAIRS: list[tuple[str, str]] = [("<|inner_prefix|>", "<|inner_suffix|>")]

# Default reasoning budget (in tokens) for thinking models, used when the model args do not
# set generation_parameters.thinking_budget. Generous by design: reasoning traces are long.
DEFAULT_THINKING_BUDGET = 5000


def _tokenizer_has_tokens(tokenizer, *tokens: str) -> bool:
    """Whether the tokenizer knows every given string as a dedicated token (special OR not)."""
    present: set[str] = set()
    try:
        present |= set(tokenizer.get_vocab() or {})  # includes added tokens, special or not
    except Exception:
        pass
    present |= set(getattr(tokenizer, "added_tokens_encoder", {}) or {})
    present |= set(getattr(tokenizer, "all_special_tokens", []) or [])
    return all(tok in present for tok in tokens)


def declared_reasoning_tags(tokenizer) -> Optional[tuple[str, str]]:
    """The reasoning tag pair this model ships as dedicated tokens (e.g. Mistral ``[THINK]``), if any.

    Matches whether or not the tokens are flagged *special*: the model is a reasoning model either
    way, and the tags must stay non-special so they survive decoding (see `reasoning_tags_are_special`).
    """
    for start, end in DECLARED_REASONING_TAG_PAIRS:
        if _tokenizer_has_tokens(tokenizer, start, end):
            return (start, end)
    return None


def toggled_reasoning_tags(tokenizer) -> Optional[tuple[str, str]]:
    """The reasoning tag pair this model ships as dedicated tokens, with reasoning toggled through the
    chat template (e.g. Apertus ``<|inner_prefix|>``), if any. Not by itself a sign that it reasons."""
    for start, end in TOGGLED_REASONING_TAG_PAIRS:
        if _tokenizer_has_tokens(tokenizer, start, end):
            return (start, end)
    return None


def resolve_reasoning_tags(tokenizer) -> tuple[str, str]:
    """The ``(start, end)`` reasoning tags for this model: its declared or toggled dedicated pair if
    any, else the default ``<think>``/``</think>``. Used for the two-phase stop/split so the tags match
    what the model actually emits."""
    return declared_reasoning_tags(tokenizer) or toggled_reasoning_tags(tokenizer) or (THINK_START_TAG, THINK_END_TAG)


def reasoning_stop_config(tokenizer, end_tag: str) -> tuple[list[int], list[int]]:
    """How to stop phase-1 reasoning at ``end_tag``, and which ids re-close it between phases.

    Returns ``(close_tag_ids, stop_thinking_token_ids)``, the latter being only the reasoning end
    tag, never other stop tokens. Two tag families need different stop strategies:

    - **Single dedicated token** (e.g. Mistral ``[/THINK]``, one special token id): decoding with
      ``skip_special_tokens=True`` strips it from the text, so a *string* stop can never match. Stop
      on its **token id** instead, and re-close with that same id.
    - **Several ordinary tokens** (e.g. ``</think>``, which is not a special token): no single id to
      stop on, but the string survives decoding, so the **string** stop (``two_phase_generate`` passes
      ``end_tag``) works. Re-close with the tag's normal encoding; no token-id stop.
    """
    tid = None
    try:
        tid = (tokenizer.get_vocab() or {}).get(end_tag)
    except Exception:
        tid = None
    if tid is not None:
        return [tid], [tid]
    return tokenizer.encode(end_tag, add_special_tokens=False), []


# --- Channel / harmony reasoning (e.g. OVHaiLLM Olala, gpt-oss) ------------------------------------
# Some models do not wrap reasoning in <think>…</think> but emit it in a dedicated "analysis" channel
# and the answer in a "final" channel, delimited by special tokens (<|channel_start|>, <|channel_end|>,
# <|content|>). Those delimiters are *special* tokens that skip_special_tokens strips from the decoded
# text, so they cannot be matched as strings. We therefore stop phase-1 reasoning on the
# <|channel_end|> *token id*, re-prime the final channel for phase 2, and present the combined text
# with the canonical </think> delimiter so the downstream reasoning-stripping (remove_reasoning_tags /
# split_reasoning) stays uniform across tag-pair and channel models.
CHANNEL_START_TOKEN = "<|channel_start|>"
CHANNEL_END_TOKEN = "<|channel_end|>"
CHANNEL_CONTENT_TOKEN = "<|content|>"
REASONING_CHANNEL = "analysis"
ANSWER_CHANNEL = "final"


def _token_id(tokenizer, token: str) -> Optional[int]:
    try:
        return (tokenizer.get_vocab() or {}).get(token)
    except Exception:
        return None


def channel_reasoning_ids(tokenizer) -> Optional[dict]:
    """Harmony channel-reasoning token ids for this tokenizer, or None if it lacks the channel tokens.

    Returns the channel start/end/content ids plus the encoded ``analysis``/``final`` channel-name ids,
    enough to stop phase-1 reasoning at the channel boundary and re-prime the answer channel.
    """
    start = _token_id(tokenizer, CHANNEL_START_TOKEN)
    end = _token_id(tokenizer, CHANNEL_END_TOKEN)
    content = _token_id(tokenizer, CHANNEL_CONTENT_TOKEN)
    if start is None or end is None or content is None:
        return None
    try:
        analysis = tokenizer.encode(REASONING_CHANNEL, add_special_tokens=False)
        final = tokenizer.encode(ANSWER_CHANNEL, add_special_tokens=False)
    except Exception:
        return None
    if not analysis or not final:
        return None
    return {"start": start, "end": end, "content": content, "analysis": analysis, "final": final}


def _split_channels(ids: list[int], start: int, end: int, content: int) -> list[tuple[list[int], list[int]]]:
    """Split generated ids into (name ids, body ids) channels; the first may have been opened by the prompt."""
    channels: list[tuple[list[int], list[int]]] = []
    name: list[int] = []
    body: list[int] = []
    in_body = False
    for tok in ids:
        if tok in (start, end):
            if in_body:
                channels.append((name, body))
            name, body, in_body = [], [], False
        elif tok == content and not in_body:
            in_body = True
        elif in_body:
            body.append(tok)
        else:
            name.append(tok)
    if in_body:
        channels.append((name, body))
    return channels


def channel_output_text(token_ids, tokenizer, channel_ids: dict) -> Optional[str]:
    """The text of a single-phase generation of a channel model, without the channel names.

    The channel delimiters are special tokens, stripped when decoding, but the channel *names* are
    plain tokens: decoding ``<|channel_start|>final<|content|>C<|channel_end|>`` gives ``finalC``.
    This parses the generated ids into channels (a name, then a body after ``<|content|>``; the
    first channel may have been opened by the prompt, so its name may start the output or be absent),
    and returns the body of the last ``final`` channel (or of the last channel if none is named
    ``final``), preceded by the ``analysis`` bodies and the canonical ``</think>`` delimiter when the
    model reasoned, like the two-phase output. Returns None when the output has no channel structure.

    Args:
        token_ids: The generated token ids.
        tokenizer: The model tokenizer, used to decode the names and bodies.
        channel_ids: The channel token ids, from `channel_reasoning_ids`.

    Returns:
        The answer text (with the reasoning before ``</think>``), or None.
    """
    ids = list(token_ids)
    if channel_ids["content"] not in ids:
        return None
    channels = [
        (tokenizer.decode(name, skip_special_tokens=True).strip(), body)
        for name, body in _split_channels(ids, channel_ids["start"], channel_ids["end"], channel_ids["content"])
    ]
    if not channels:
        return None
    finals = [body for name, body in channels if name == ANSWER_CHANNEL]
    answer = tokenizer.decode(finals[-1] if finals else channels[-1][1], skip_special_tokens=True)
    reasoning = [
        tokenizer.decode(body, skip_special_tokens=True) for name, body in channels if name == REASONING_CHANNEL
    ]
    if reasoning:
        return "\n".join(reasoning) + THINK_END_TAG + answer
    return answer


def _prompt_opens_analysis_channel(rendered_prompt: str) -> bool:
    """Whether a rendered generation prompt primes an *open* ``analysis`` channel (e.g. Olala).

    True when the last channel opened is ``analysis`` and it is not yet closed: the channel analogue
    of `prompt_primes_thinking`. This drives detection for harmony/channel reasoning models.
    """
    idx = rendered_prompt.rfind(CHANNEL_START_TOKEN)
    if idx == -1:
        return False
    tail = rendered_prompt[idx:]
    return tail.startswith(f"{CHANNEL_START_TOKEN}{REASONING_CHANNEL}{CHANNEL_CONTENT_TOKEN}") and (
        CHANNEL_END_TOKEN not in tail
    )


@dataclass
class ReasoningSpec:
    """How a model delimits reasoning from answer, with the parameters `two_phase_generate` needs.

    Covers both tag-pair reasoning (``<think>``/``</think>``, ``[THINK]``/``[/THINK]``) and harmony
    channel reasoning (``analysis``/``final``). ``is_channel`` is only informational; the backend
    passes the remaining fields straight to `two_phase_generate`, which is format-agnostic.
    """

    is_channel: bool
    label: str  # for logging: the end tag, or "analysis->final channel"
    between_ids: list[int]  # appended to the phase-1 tokens: close reasoning + open the answer
    text_delimiter: str  # inserted between reasoning and answer in the combined decoded text
    stop_token_ids: list[int]  # phase-1 stop token ids
    stop_strings: list[str]  # phase-1 stop strings
    trailing_strip_ids: list[int]  # ids phase-1 may leave trailing, stripped before re-appending
    trailing_strip_text: str  # text phase-1 may leave trailing, stripped before the delimiter


def resolve_reasoning_spec(tokenizer) -> ReasoningSpec:
    """Build the reasoning-delimiter spec for this model: harmony channels if present, else tag pair."""
    ch = channel_reasoning_ids(tokenizer)
    if ch is not None:
        # Between phases: close the analysis channel and open the final channel.
        between = [ch["end"], ch["start"], *ch["final"], ch["content"]]
        return ReasoningSpec(
            is_channel=True,
            label=f"{REASONING_CHANNEL}->{ANSWER_CHANNEL} channel",
            between_ids=between,
            text_delimiter=THINK_END_TAG,  # canonical delimiter so downstream stripping stays uniform
            stop_token_ids=[ch["end"]],  # stop phase-1 analysis at <|channel_end|>
            stop_strings=[],  # the channel delimiters are special tokens: no string to stop on
            trailing_strip_ids=[ch["end"]],  # phase 1 stops on <|channel_end|> (kept in token_ids)
            trailing_strip_text="",  # that delimiter is a special token, never in the decoded text
        )
    tags = resolve_reasoning_tags(tokenizer)
    close_tag_ids, stop_token_ids = reasoning_stop_config(tokenizer, tags[1])
    return ReasoningSpec(
        is_channel=False,
        label=tags[1],
        between_ids=close_tag_ids,
        text_delimiter=tags[1],
        stop_token_ids=stop_token_ids,
        stop_strings=[tags[1]],
        trailing_strip_ids=close_tag_ids,
        trailing_strip_text=tags[1],
    )


def reasoning_tags_are_special(tokenizer, tags: tuple[str, str]) -> bool:
    """Whether both tags are flagged as *special* tokens.

    When they are, decoding with ``skip_special_tokens=True`` (the default in every generative
    backend) strips them from the output text, so the phase-1 stop (matched on the tag string) and
    the downstream reasoning-tag stripping both fail silently. Such a model needs its reasoning tags
    made non-special, or the output decoded with ``skip_special_tokens=False``.
    """
    special = set(getattr(tokenizer, "all_special_tokens", []) or [])
    return all(tag in special for tag in tags)


def ensure_reasoning_tags_decodable(
    tokenizer, tags: tuple[str, str], skip_special_tokens: bool, token_id_stop_supported: bool = False
) -> None:
    """Raise if two-phase thinking generation cannot delimit the reasoning from the answer.

    Called when the model is a thinking model. The phase-1 stop works if **either**:
    - the end tag survives decoding (not special, or ``skip_special_tokens=False``) -> string stop, or
    - the backend can stop on the end tag's **token id** and such an id exists (e.g. Mistral
      ``[/THINK]``) -> token-id stop, which is robust to the tag being stripped from the text.

    If neither holds (the tag is stripped from the decoded text and we cannot fall back to a token-id
    stop), two-phase would silently score the reasoning as the answer -> fail fast with guidance.
    """
    if not (skip_special_tokens and reasoning_tags_are_special(tokenizer, tags)):
        return  # the tag survives decoding -> string stop works
    _, stop_thinking_token_ids = reasoning_stop_config(tokenizer, tags[1])
    if token_id_stop_supported and stop_thinking_token_ids:
        return  # robust token-id stop will handle the stripped tag
    raise ValueError(
        f"Reasoning tags {tags} are registered as special tokens, so decoding with "
        "skip_special_tokens=True strips them from the generated text and two-phase thinking "
        "generation cannot work here (the reasoning is never delimited from the answer). Use the vLLM "
        "backend (which stops on the tag's token id), make these tags non-special in the tokenizer, or "
        "run with skip_special_tokens=False."
    )


@dataclass
class ThinkingGenSample:
    """One generated sample as returned by a backend's ``generate_fn``.

    ``text`` and ``token_ids`` should *exclude* the stop sequence (``</think>``); the orchestrator
    appends it once. If a backend leaves a trailing end tag in either (e.g. vLLM keeps the stop token
    in ``token_ids`` but strips it from ``text``), the orchestrator drops one before re-appending, so
    it ends up present exactly once in both.

    ``ended_at_eos`` is True when phase-1 generation stopped because the model emitted EOS (it ended
    its turn), as opposed to stopping at the reasoning end tag or the thinking budget. A backend that
    cannot tell leaves it False. When True, the sample is already a complete response (reasoning and
    answer) and the orchestrator returns it as-is, with no end tag appended and no answer phase.

    ``hit_max_tokens`` is True when generation stopped because it reached the requested number of
    new tokens (False: it stopped on a stop string/token or EOS). Backends that cannot tell leave it
    None, and the orchestrator then compares the number of generated tokens to the request.

    ``loop_stopped`` is True when the reasoning was stopped early because it was looping (see
    lighteval.models.loop_stop); the orchestrator closes it like a reasoning that hit its budget.
    """

    text: str
    token_ids: list[int]
    ended_at_eos: bool = False
    hit_max_tokens: Optional[bool] = None
    loop_stopped: bool = False


# A backend generation primitive: given a batch of pre-tokenized prompts, a max number of new
# tokens, the stop strings, the reasoning end-tag token id(s) to also stop on (``stop_thinking_token_ids``:
# only the reasoning end tag, and empty unless it is a single dedicated token, e.g. Mistral
# ``[/THINK]``), and the number of samples per prompt, return one list of samples per prompt (outer
# list aligned with ``inputs``; inner list has ``num_samples`` entries).
GenerateFn = Callable[[list[list[int]], Optional[int], list[str], list[int], int], list[list[ThinkingGenSample]]]

# A backend primitive that generates the reasoning phase while stopping looping generations as they
# go (same arguments as `GenerateFn`, plus the `LoopStopConfig`). Backends that cannot do it natively
# leave it out, and `two_phase_generate` falls back to `chunked_loop_stop_generate`.
LoopStopGenerateFn = Callable[
    [list[list[int]], int, list[str], list[int], int, LoopStopConfig], list[list[ThinkingGenSample]]
]


def _hit_max_tokens(sample: ThinkingGenSample, requested: int) -> bool:
    if sample.hit_max_tokens is not None:
        return sample.hit_max_tokens
    return len(sample.token_ids) >= requested


@dataclass
class _ChunkedSample:
    """A reasoning being generated chunk by chunk (see `chunked_loop_stop_generate`)."""

    monitor: LoopMonitor
    text: str = ""
    token_ids: list[int] = field(default_factory=list)
    ended_at_eos: bool = False
    hit_max_tokens: bool = False
    loop_stopped: bool = False
    done: bool = False

    def add(self, sample: ThinkingGenSample, requested: int) -> None:
        self.text += sample.text
        self.token_ids = self.token_ids + list(sample.token_ids)
        self.ended_at_eos = sample.ended_at_eos
        self.hit_max_tokens = _hit_max_tokens(sample, requested)

    def needs_more(self, budget: int, decode_fn: Callable[[list[int]], str]) -> bool:
        """After a chunk: decide whether this reasoning continues (and settle it if not)."""
        if self.done:
            return False
        if self.ended_at_eos or not self.hit_max_tokens:
            self.done = True  # the reasoning closed (or the turn ended) in this chunk: never cut it
            return False
        # At least one character per token, so this many tokens give enough text for the checks.
        window = LOOP_TAIL_CHARS
        stop_at = self.monitor.update(len(self.token_ids), lambda k: decode_fn(self.token_ids[max(0, k - window) : k]))
        if stop_at is not None:
            self.loop_stopped = True
            self.done = True
            return False
        if len(self.token_ids) >= budget:
            self.done = True
            return False
        return True

    def to_sample(self) -> ThinkingGenSample:
        return ThinkingGenSample(
            text=self.text,
            token_ids=list(self.token_ids),
            ended_at_eos=self.ended_at_eos,
            hit_max_tokens=self.hit_max_tokens,
            loop_stopped=self.loop_stopped,
        )


def chunked_loop_stop_generate(
    inputs: list[list[int]],
    budget: int,
    stop_strings: list[str],
    stop_token_ids: list[int],
    num_samples: int,
    loop_stop: LoopStopConfig,
    generate_fn: GenerateFn,
    decode_fn: Callable[[list[int]], str],
) -> list[list[ThinkingGenSample]]:
    """Reasoning phase with loop stopping, for backends without native support.

    Generates the reasoning in chunks of ``loop_stop.chunk_size`` tokens. After each chunk, the loop
    checks due inside it (one every ``loop_stop.interval`` tokens) are run on the decoded tail of the
    reasoning. A reasoning that closed (end tag or EOS) during the chunk is never cut; one confirmed as
    looping is stopped; the others are resubmitted as prompt + reasoning so far. The first chunk draws
    ``num_samples`` samples per prompt; each sample then continues on its own.

    Restarting a generation from its own tokens does not reproduce exactly the tokens an
    uninterrupted generation would have produced (tiny numerical differences between processing a
    prompt and decoding token by token), so long reasoning traces differ slightly from a run without
    loop stopping, even when they do not loop.
    """
    first_request = min(loop_stop.chunk_size, budget)
    first = generate_fn(inputs, first_request, stop_strings, stop_token_ids, num_samples)
    states: list[list[_ChunkedSample]] = []
    for samples in first:
        row = [_ChunkedSample(monitor=LoopMonitor(loop_stop)) for _ in samples]
        for state, sample in zip(row, samples):
            state.add(sample, first_request)
        states.append(row)

    while True:
        # Samples may have generated different numbers of tokens (e.g. a backend that re-encodes its
        # text): group the ones that continue by the size of their next chunk, one call per group.
        groups: dict[int, list[tuple[int, int]]] = {}
        for i, row in enumerate(states):
            for j, state in enumerate(row):
                if state.needs_more(budget, decode_fn):
                    request = min(loop_stop.chunk_size, budget - len(state.token_ids))
                    groups.setdefault(request, []).append((i, j))
        if not groups:
            break
        for request, members in groups.items():
            outputs = generate_fn(
                [list(inputs[i]) + states[i][j].token_ids for i, j in members],
                request,
                stop_strings,
                stop_token_ids,
                1,
            )
            for (i, j), samples in zip(members, outputs):
                states[i][j].add(samples[0], request)

    return [[state.to_sample() for state in row] for row in states]


def prompt_primes_thinking(rendered_prompt: str, tags: tuple[str, str] = (THINK_START_TAG, THINK_END_TAG)) -> bool:
    """Whether a rendered generation prompt primes an *open* reasoning block.

    A thinking model's generation prompt ends inside an unclosed start tag (e.g. DeepSeek-R1
    primes ``<think>\\n``), so the model must emit the end tag before its answer. This must NOT
    fire on templates that merely reference the start tag when formatting *previous* assistant
    turns but never open one for generation (e.g. OpenLLM-France/Luciole-1B-Instruct-1.1), nor on
    templates that emit an already-closed empty ``<think></think>`` block when reasoning is
    disabled (e.g. Qwen3 with enable_thinking=False). We therefore require the last start tag
    to have no matching end tag after it.
    """
    start_tag, end_tag = tags
    idx = rendered_prompt.rfind(start_tag)
    if idx == -1:
        return False
    return end_tag not in rendered_prompt[idx:]


def detect_thinking_model(  # noqa: C901
    tokenizer, use_chat_template: bool, enable_thinking: Optional[bool], chat_template_kwargs: Optional[dict] = None
) -> bool:
    """Decide from the tokenizer chat template whether the model reasons before answering.

    We look for any of three signals:

    0. **Ships reasoning tokens** (e.g. Mistral/Magistral/Ministral ``[THINK]``/``[/THINK]``):
       these dedicated vocabulary tokens (special or not) only ship with reasoning checkpoints, so
       their presence is itself the signal. This is the *only* reliable cue for such models, because
       they self-emit the tags; nothing is primed in the prompt and there is no toggle. It is
       vocab-based, so it does not need an HF ``chat_template`` and works for vLLM's Mistral/tekken
       tokenizer (which has no ``chat_template`` attribute), hence checked before that guard.
       Models whose reasoning tokens are *toggled* by the chat template (e.g. Apertus
       ``<|inner_prefix|>``/``<|inner_suffix|>``, off by default) are instead thinking only when the
       configured prompt differs from the prompt rendered with ``enable_thinking=False``.
    1. **Primes an open start tag** (e.g. DeepSeek-R1): the configured generation prompt ends inside
       an unclosed ``<think>`` (`prompt_primes_thinking`), so the model must reason first.
    2. **Toggle-responsive template** (e.g. Qwen3): turning thinking *off* changes the generation
       prompt around the ``<think>`` tag: Qwen3 injects an empty ``<think></think>`` to *suppress*
       reasoning when ``enable_thinking=False`` and omits it when enabled. If the on/off renders
       differ and involve ``<think>``, the model reasons when thinking is enabled. This catches
       models that emit ``<think>`` themselves rather than priming it in the prompt.

    Templates that merely mention ``<think>`` when re-encoding past assistant turns but render the
    *same* generation prompt regardless of ``enable_thinking`` (e.g. OpenLLM-France/Luciole-1B-
    Instruct-1.1) match no signal and are correctly treated as non-thinking. The fundamental limit:
    a checkpoint that self-emits ``<think>`` as a *plain string* (no special token) while sharing
    such a template is indistinguishable from a non-thinking sibling, and runs single-phase.
    """
    if not use_chat_template:
        return False

    # Signal 0: the model ships dedicated reasoning tokens (e.g. Mistral [THINK]/[/THINK]), special
    # or not. Structural evidence that the model reasons, so (like signal 1) it fires regardless of
    # ``enable_thinking``: such models self-emit the tags and have no toggle to suppress. Vocab-based,
    # so it runs *before* the chat_template guard below: the Mistral/tekken tokenizer has no HF
    # ``chat_template`` attribute, and bailing out there would miss these models.
    if declared_reasoning_tags(tokenizer) is not None:
        return True

    # Signals 1-2 render the chat template, so a tokenizer without one cannot be probed further.
    if getattr(tokenizer, "chat_template", None) is None:
        return False

    tags = resolve_reasoning_tags(tokenizer)
    # chat_template_kwargs take precedence over the enable_thinking model arg (as in the prompt manager).
    if chat_template_kwargs and chat_template_kwargs.get("enable_thinking") is not None:
        enable_thinking = bool(chat_template_kwargs["enable_thinking"])

    def _render(et: Optional[bool]) -> str:
        # Render exactly as the eval will: forward the same chat_template_kwargs (e.g.
        # reasoning_effort) so a template that only primes <think> in a given reasoning mode is
        # detected in that mode. Needed for models that gate reasoning on a template kwarg rather than
        # enable_thinking (e.g. Bielik's reasoning_effort).
        extra = {**(chat_template_kwargs or {}), **({"enable_thinking": et} if et is not None else {})}
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": ""}],
            tokenize=False,
            add_generation_prompt=True,
            **extra,
        )

    # Signal 0c: the model ships a toggled reasoning tag pair (e.g. Apertus): it reasons exactly when
    # the configured prompt differs from the prompt rendered with thinking off. With the default
    # configuration (Apertus reasoning is off unless enable_thinking=True) both renders are equal.
    if toggled_reasoning_tags(tokenizer) is not None:
        try:
            return _render(enable_thinking) != _render(False)
        except Exception:
            return False

    # Signal 0b: harmony channel reasoning (e.g. OVHaiLLM Olala, gpt-oss): the configured generation
    # prompt primes an open ``analysis`` channel. Detected by rendering, since the channel delimiters
    # are special tokens; forwarding chat_template_kwargs lets a template that gates reasoning on, e.g.,
    # reasoning_effort be probed in its configured mode (and disabled via reasoning_effort stays off).
    if channel_reasoning_ids(tokenizer) is not None:
        try:
            if _prompt_opens_analysis_channel(_render(enable_thinking)):
                return True
        except Exception:
            pass

    # Signal 1: the configured generation prompt primes an open start tag.
    try:
        rendered_cfg = _render(enable_thinking)
    except Exception:
        try:
            rendered_cfg = _render(None)
        except Exception as e:
            logger.warning(f"Could not render chat template to detect a thinking model: {e}")
            return False
    if prompt_primes_thinking(rendered_cfg, tags):
        return True

    # The user explicitly disabled reasoning: honour it for the toggle probe below.
    if enable_thinking is False:
        return False

    # Signal 2: a thinking-mode template renders a different generation prompt when reasoning is
    # turned off (Qwen3 injects an empty <think></think> to suppress it). If on/off differ around
    # the start tag, the model reasons when thinking is enabled (the configured/default mode).
    try:
        rendered_on = _render(True)
        rendered_off = _render(False)
    except Exception:
        # Template does not support the enable_thinking toggle -> no signal-2 evidence.
        return False
    return rendered_on != rendered_off and (tags[0] in rendered_off or tags[0] in rendered_on)


def thinking_answer_budget(
    doc, answer_budget: Optional[int], is_thinking_model: bool, overridden: bool = False
) -> Optional[int]:
    """Answer budget for ``doc``: ``answer_budget``, or for a thinking model the task's own one.

    For a thinking model, the task's ``thinking_generation_size`` (copied to the doc) replaces
    ``answer_budget`` unless the budget was set explicitly by the user (``overridden``, e.g.
    ``max_new_tokens`` in the model arguments).
    """
    if not is_thinking_model or overridden:
        return answer_budget
    thinking_size = getattr(doc, "thinking_generation_size", None)
    return answer_budget if thinking_size is None else thinking_size


def resolve_is_thinking_model(
    tokenizer,
    use_chat_template: bool,
    enable_thinking: Optional[bool],
    thinking_budget_is_set: bool,
    chat_template_kwargs: Optional[dict] = None,
) -> bool:
    """Whether to use two-phase thinking generation for this model.

    Decided only by whether the model reasons in this configuration (`detect_thinking_model`, which
    takes ``enable_thinking`` and ``chat_template_kwargs`` into account). A ``thinking_budget`` does
    not turn two-phase on: it only sets the reasoning budget when the model does reason, and is
    ignored (with a warning) otherwise, e.g. when reasoning is disabled through the chat template.
    """
    is_thinking = detect_thinking_model(tokenizer, use_chat_template, enable_thinking, chat_template_kwargs)
    if thinking_budget_is_set and not is_thinking:
        logger.warning(
            "thinking_budget is set but the model does not reason in this configuration: "
            "it is ignored and generation runs in a single phase (capped by the answer budget)."
        )
    return is_thinking


def _generate_reasoning(
    inputs: list[list[int]],
    budget: int,
    stop_strings: list[str],
    stop_token_ids: list[int],
    num_samples: int,
    generate_fn: GenerateFn,
    loop_stop: Optional[LoopStopConfig],
    loop_stop_generate_fn: Optional[LoopStopGenerateFn],
    decode_fn: Optional[Callable[[list[int]], str]],
) -> list[list[ThinkingGenSample]]:
    """Phase 1 of `two_phase_generate`: the reasoning, with loop stopping when configured."""
    if loop_stop is None:
        return generate_fn(inputs, budget, stop_strings, stop_token_ids, num_samples)
    if loop_stop_generate_fn is not None:
        return loop_stop_generate_fn(inputs, budget, stop_strings, stop_token_ids, num_samples, loop_stop)
    if decode_fn is None:
        raise ValueError("Loop stopping without native backend support needs a decode_fn.")
    return chunked_loop_stop_generate(
        inputs, budget, stop_strings, stop_token_ids, num_samples, loop_stop, generate_fn, decode_fn
    )


def _close_reasoning_tokens(
    tokens: list[int],
    close_tag_ids: list[int],
    trailing_strip_ids: list[int],
    end_tag: Optional[str],
    decode_fn: Optional[Callable[[list[int]], str]],
) -> list[int]:
    """Phase-1 token ids followed by the reasoning end tag exactly once.

    A backend stopping on the end tag (vLLM) keeps the tag's tokens in ``token_ids``. When they match
    ``trailing_strip_ids`` they are replaced by ``close_tag_ids``. The model can however write the tag
    with another tokenization: merged with what follows (Olmo-3 writes ``</`` ``think`` ``>\\n\\n``),
    or as plain text instead of its special token (Ministral sometimes writes ``[`` ``/`` ``TH``
    ``INK`` ``]`` rather than the ``[/THINK]`` token). An exact match then fails, and appending the
    tag would double it, an out-of-distribution answer context on which such models often end their
    turn at once. So when the decoded tail already contains ``end_tag`` (only given for
    string-stopped tags), the model's own closing tokens are kept as generated and nothing is
    appended. The tail spans as many tokens as the tag has characters (a token decodes to at least
    one character), and phase 1 stops at the first occurrence of the tag, so a tag found in the tail
    can only be that stop.
    """
    if trailing_strip_ids and tokens[-len(trailing_strip_ids) :] == trailing_strip_ids:
        return tokens[: -len(trailing_strip_ids)] + close_tag_ids
    tail = tokens[-(max(len(close_tag_ids), len(end_tag or "")) + 2) :]
    if end_tag and decode_fn is not None and end_tag in decode_fn(tail):
        return tokens
    return tokens + close_tag_ids


def two_phase_generate(
    *,
    inputs: list[list[int]],
    context: list[str],
    thinking_budget: int,
    answer_budget: Optional[int],
    num_samples: int,
    generate_fn: GenerateFn,
    close_tag_ids: list[int],
    end_tag: str = THINK_END_TAG,
    stop_thinking_token_ids: Optional[list[int]] = None,
    stop_thinking_strings: Optional[list[str]] = None,
    trailing_strip_ids: Optional[list[int]] = None,
    trailing_strip_text: Optional[str] = None,
    loop_stop: Optional[LoopStopConfig] = None,
    loop_stop_generate_fn: Optional[LoopStopGenerateFn] = None,
    decode_fn: Optional[Callable[[list[int]], str]] = None,
) -> list[ModelResponse]:
    """Two-phase generation for thinking models, shared by every generative backend.

    Phase 1 generates the reasoning, stopping at the end tag, at ``thinking_budget`` tokens, or when
    the model ends its turn with EOS. A sample that ended on EOS is already a complete response and is
    returned as-is (no end tag appended, no answer phase) -- appending ``</think>`` there would mark
    the whole output as reasoning and the downstream reasoning-stripping would then discard the
    answer. Otherwise the end tag is re-appended (closing a reasoning that hit the budget, and
    restoring the tag the stop condition strips) and phase 2 generates the answer with
    ``answer_budget`` tokens. The returned text/tokens concatenate both phases, so downstream
    reasoning-tag stripping and the details logs see the full generation.

    ``generate_fn`` is the backend primitive (see `GenerateFn`); ``end_tag`` is the reasoning end
    tag (``</think>`` or e.g. Mistral ``[/THINK]``) and ``close_tag_ids`` are its token ids for
    this tokenizer. ``stop_thinking_token_ids`` lets phase 1 stop on the end tag's token id instead
    of its string, needed when the tag is a special token that decoding strips from the text
    (Mistral); empty for string tags (``</think>``). See `reasoning_stop_config`.

    With ``loop_stop`` set, a reasoning that loops is stopped early (see lighteval.models.loop_stop)
    and then closed and answered like a reasoning that hit its budget: it counts in
    ``reasoning_truncated`` and in ``reasoning_loop_stopped``. Phase 1 then uses the backend's native
    ``loop_stop_generate_fn`` if given, else `chunked_loop_stop_generate` (which needs ``decode_fn``).
    """
    stop_thinking_token_ids = list(stop_thinking_token_ids or [])
    # Defaults reproduce the tag-pair behavior: stop on the end tag string, strip a trailing end tag.
    # Channel models decouple these (stop on <|channel_end|>'s id, re-open the final channel) via the
    # explicit params below.
    stop_thinking_strings = [end_tag] if stop_thinking_strings is None else list(stop_thinking_strings)
    trailing_strip_ids = close_tag_ids if trailing_strip_ids is None else list(trailing_strip_ids)
    trailing_strip_text = end_tag if trailing_strip_text is None else trailing_strip_text
    # Phase 1: reasoning, stopped at the reasoning boundary (by string and/or by token id), at the
    # budget, or when the model ends its turn with EOS.
    thinking_samples = _generate_reasoning(
        inputs,
        thinking_budget,
        stop_thinking_strings,
        stop_thinking_token_ids,
        num_samples,
        generate_fn,
        loop_stop,
        loop_stop_generate_fn,
        decode_fn,
    )

    # Flatten the phase-1 samples, remembering which doc each belongs to.
    flat_doc: list[int] = []
    flat_samples: list[ThinkingGenSample] = []
    samples_per_doc: list[int] = []
    for i, samples in enumerate(thinking_samples):
        samples_per_doc.append(len(samples))
        for sample in samples:
            flat_doc.append(i)
            flat_samples.append(sample)

    # Decide per sample whether an answer phase is needed. A sample whose phase 1 ended on EOS is
    # already complete (the model finished its turn, answer included): keep it as-is, with no end tag
    # and no phase 2. Only samples that stopped at the end tag (ready to answer) or hit the thinking
    # budget (truncated reasoning, force-closed) get an answer phase.
    thinking_texts: list[str] = []
    thinking_tokens: list[list[int]] = []
    reasoning_truncated: list[bool] = []
    reasoning_loop_stopped: list[bool] = []
    phase2_index: list[Optional[int]] = []  # position of this sample in answer_samples, or None
    phase2_inputs: list[list[int]] = []
    for sample, i in zip(flat_samples, flat_doc):
        if sample.ended_at_eos:
            thinking_texts.append(sample.text)
            thinking_tokens.append(list(sample.token_ids))
            reasoning_truncated.append(False)
            reasoning_loop_stopped.append(False)
            phase2_index.append(None)
        else:
            # Close the reasoning and open the answer once (also force-closes a reasoning that hit the
            # budget). Strip the trailing phase-1 stop first: vLLM keeps the stop token in token_ids
            # (not in text), and doubling it would corrupt the answer-phase context.
            raw_tokens = _close_reasoning_tokens(
                list(sample.token_ids),
                close_tag_ids,
                trailing_strip_ids,
                end_tag if end_tag in stop_thinking_strings else None,
                decode_fn,
            )
            raw_text = (
                sample.text[: -len(trailing_strip_text)]
                if (trailing_strip_text and sample.text.endswith(trailing_strip_text))
                else sample.text
            )
            text = raw_text + end_tag
            tokens = raw_tokens
            thinking_texts.append(text)
            thinking_tokens.append(tokens)
            # Budget was measured against the raw phase-1 length (before the strip). A reasoning
            # stopped in a loop is cut too, and is also counted on its own.
            reasoning_truncated.append(sample.loop_stopped or len(sample.token_ids) >= thinking_budget)
            reasoning_loop_stopped.append(sample.loop_stopped)
            phase2_index.append(len(phase2_inputs))
            phase2_inputs.append(list(inputs[i]) + tokens)

    # Phase 2: answer, continuing after the (now closed) reasoning. One sample each, since the
    # reasoning that precedes it is already fixed. Skipped entirely when every sample ended on EOS.
    answer_samples = generate_fn(phase2_inputs, answer_budget, [], [], 1) if phase2_inputs else []

    responses: list[ModelResponse] = []
    flat = 0
    for i, n in enumerate(samples_per_doc):
        texts: list[str] = []
        token_ids: list[list[int]] = []
        answer_truncated: list[bool] = []
        reason_truncated: list[bool] = []
        loop_stopped: list[bool] = []
        for _ in range(n):
            j = phase2_index[flat]
            if j is None:
                # EOS-complete sample: the phase-1 output is the whole response.
                texts.append(thinking_texts[flat])
                token_ids.append(thinking_tokens[flat])
                answer_truncated.append(False)
                reason_truncated.append(False)
                loop_stopped.append(False)
            else:
                answer = answer_samples[j][0]
                texts.append(thinking_texts[flat] + answer.text)
                token_ids.append(thinking_tokens[flat] + list(answer.token_ids))
                # Keep the two budgets separate: the answer phase vs the reasoning phase.
                answer_truncated.append(bool(answer_budget is not None and len(answer.token_ids) >= answer_budget))
                reason_truncated.append(reasoning_truncated[flat])
                loop_stopped.append(reasoning_loop_stopped[flat])
            flat += 1
        responses.append(
            ModelResponse(
                input=context[i],
                text=texts,
                output_tokens=token_ids,
                input_tokens=list(inputs[i]),
                output_truncated=answer_truncated,
                reasoning_truncated=reason_truncated,
                reasoning_loop_stopped=loop_stopped,
            )
        )
    return responses
