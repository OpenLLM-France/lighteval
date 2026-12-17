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

"""RAG Luciole benchmark, protocol version 2 — citation-aware grounded QA evaluation.

Version 1 stays in ``community_tasks/luciole_rag.py`` (tasks ``luciole_rag:*``),
frozen, so that runs and task lists made with it keep working; this module
defines version 2 under its own task names (``luciole_rag_v2:*``), so results of
the two versions never share a key. Both read the same ``LUCIOLE_RAG_*``
environment variables.

Reads rows from Hugging Face datasets (see ``DATASET_SOURCES``) and rebuilds
the system prompt at evaluation time.

Row schema (one per example)
----------------------------
- ``id``: stable example identifier
- ``query``: user question
- ``retrieved_documents``: list[str], retrieved context chunks
- ``titles``: list[str], aligned with ``retrieved_documents``
- ``supporting_index``: list[int], zero-based indices of gold/supporting chunks
- ``answer``: expected answer (empty when ``supporting_index`` is empty,
  marking the row as unanswerable)
- ``required_index`` (optional): the supporting chunks a complete answer must
  cite. Without it every supporting chunk is required. OpenRAG Bench sets it to
  the chunks its question was generated from; its other supporting chunks are
  alternative evidence, which can stand in for a required one.

Tasks
-----
One ``luciole_rag_v2:<subset>`` task per subset (``hotpotqa``,
``hotpot_native_french``, ``tatqa``, ``openrag_bench``).
All subsets are read from the private ``OpenLLM-France/Luciole_RAG_bench``
(needs a Hugging Face token with access to the organization), built by
``evaluation/luciole_rag_bench/build_luciole_rag_eval.py`` of
OpenLLM-France/Luciole-Training. ``openrag_bench`` is the ``reranked_gold``
split of OpenRAG Bench (``luciole`` config of the private
``OpenLLM-France/OpenRAG-Bench``); its 83 natural unanswerables come on top
of the synthetic ones. Each subset also has a
``luciole_rag_v2:<subset>_generic`` variant whose refusal rule asks to say that
the documents do not allow an answer and to invite the user to rephrase,
instead of imposing an exact refusal phrase; it measures the decision to
refuse apart from obeying the phrase, so it has no ``refusal_format_*``
metrics and measures refusals only with the judge.

Synthetic unanswerables come with the dataset: about half of the answerable
rows of each split were turned into unanswerables by the builder, which removes their supporting
chunks, replaces each one by a non-supporting chunk of another row of the
same split, related to the question and of similar length (so that neither
the chunk count nor the context length gives the clone away), then has two
judges of different kinds (an LLM context judge, then Jev) confirm that the
documents left do not answer the question. A clone that fails either check
stays in the split as its answerable original.
Such rows have an empty ``supporting_index`` and ``synthetic_unanswerable``
set; the task reads every row as it is. One run fills both the answer/citation
metrics (on answerable rows) and the refusal metrics (on unanswerable rows).

Prompt
------
Built per row in the format of the ``sft_mix_1112`` config of
``OpenLLM-France/Luciole_RAG``, the training data: an English system prompt
for every row, French ones included, holding the rules, then the chunks in XML
(``<documents>``, one ``<document id="N" filename="title">`` per chunk,
numbered from 1). It has a single citation rule (each quoted excerpt is
wrapped inline in ``<ref id="N">...</ref>``, copied verbatim from document
``N``) and a single refusal rule that instructs the model to reply with one
**canonical refusal phrase** verbatim, in the language of the question.
Detection of refusal is lenient: it matches the shorter invariant core of the
canonical phrase (e.g. ``do not allow me to answer`` / ``ne permettent pas de
répondre``), so common paraphrases of the prefix ("The provided context...",
"The available/retrieved documents...") still count as refusals. The language of the refusal phrase
(FR/EN) is the subset's (``SUBSET_LANGUAGE``): French for hotpot_native_french, English otherwise.

Refusal metrics
---------------
The ``refusal_format_*`` metrics are pattern-based: they answer "did the
response match a known refusal wording?", not "did the model refuse?". A model
refusing in wording the patterns do not cover scores 0 there.
``refusal_judge_recall`` answers the behavioural question and needs the judge;
on Luciole-1B the two differ by ~30 points, so a low pattern score means
"off-pattern", not "does not refuse". An empty output counts as no refusal in
both. Read ``refusal_judge_recall`` with ``refusal_judge_coverage``, the share
of unanswerable rows whose verdict could be read.

``refusal_judge_precision`` and ``refusal_judge_f1`` put the two judges
together, refusal as the positive class: the refusal judge decides on the
unanswerable rows (refused: true positive, else false negative), the factual
judge's ``refused`` flag on the answerable rows (refused: false positive).
Precision is the share of judged refusals that fall on unanswerable rows, and
the F1 is computed on the corpus, 2·TP / (2·TP + FP + FN); rows whose verdict
could not be read are left out. Both need the two judges, so they exist only
on the tasks run with the judge (see Judge).

Citation metrics
----------------
Citations are scored on chunk numbers against the supporting chunks, so
duplicate titles and positional TAT-QA labels ("Paragraph 3") stay
unambiguous. ``citation_*_fuzzy`` credits a cited number alone;
``citation_*_strict`` also requires every excerpt quoted under that number to
appear verbatim in the chunk (case, spacing and ``...`` elisions aside).

Answer metrics
--------------
``answer_em`` and ``answer_em_fuzzy`` read the whole response, the excerpts
quoted in ``<ref>`` tags included. A quoted supporting chunk usually holds the
answer, so a citing model can score a hit while stating a wrong value: "$19.1
million <ref id="1">... increased by $8.7 million ...</ref>" matches gold
"$8.7 million". Dropping the excerpts was measured on 29 saved runs and not
kept: tatqa hits fell from 1331 to 1025, but 237 of the 308 lost hits were
sentence-long golds that the response paraphrases correctly and only the quote
states verbatim. Read answer_em as "the response contains the gold", quotes
included, and use the factual judge for correctness.

Responses are stripped of ``<think>`` reasoning traces before scoring; see
``strip_reasoning``.

Protocol version
----------------
Version 2 changes, compared with version 1:

- prompt: the layout of the training data, with English rules, the chunks as
  numbered XML documents and citations by document number (``<ref id="N">``);
- synthetic unanswerables: built once and published with the dataset instead
  of at evaluation time; each removed supporting chunk is replaced by a
  related non-supporting chunk of another row, instead of only being removed,
  and two judges confirm each clone (``LUCIOLE_RAG_DROP_RATIO`` is
  gone);
- answer matching: markup removed (the text of ``<ref>`` excerpts is kept),
  whole words only, and numeric golds compared by value regardless of sign and
  of a scale word following the number;
- citations: scored on chunk numbers, with strict metrics checking the quoted
  excerpt; F1 is 0 when expected sources are not cited;
  ``distractor_citation_rate`` is removed;
- judges: an unreadable refusal flag drops the row instead of counting as no
  refusal (the factual judge reads a missing one as no refusal), the factual
  judge grades the final answer rather than a reasoning trace, a refusal scores
  1 whatever score the judge gives, and a non-integer score drops the row;
  ``factual_judge_accuracy_gt_4`` is renamed ``factual_judge_accuracy_ge_4``,
  the threshold it always applied (scores 4 and 5);
- subsets: ``hotpot_native_french`` and ``openrag_bench`` added,
  ``hotpotqa_fr``, ``piaf``, ``squad2_fr_pragnakalp`` and ``newsquadfr``
  removed, all read from ``OpenLLM-France/Luciole_RAG_bench`` pinned to a
  commit; ``<subset>_generic`` variants added.

Scores are not directly comparable across versions; rerun both models under
the same protocol/settings.
Generation budget, judge model/backend and reasoning stripping
must also be held fixed when comparing runs.

Settings
--------
Read from the environment when the module is imported, except the row count:

- ``LUCIOLE_RAG_GENERATION_SIZE`` (default 2048): max new tokens per response.
  With lighteval's two-phase thinking generation it bounds the answer only,
  the reasoning trace having its own ``thinking_budget``.
- ``LUCIOLE_RAG_SHUFFLE_CHUNKS`` (default 1): deterministic per-row shuffle
  of the chunk order.
- ``LUCIOLE_RAG_STRIP_REASONING`` (default 1): strip ``<think>`` traces
  before scoring.
- ``LUCIOLE_RAG_HF_REPO`` (default unset): read every subset from this repo
  or directory (the builder's ``--output``), unpinned, instead of the
  published build.
- ``LUCIOLE_RAG_USE_JUDGE`` (default unset: judge on the ``_generic``
  variants only) and the judge variables: see Judge. The ``<subset>_generic``
  variants have no refusal metric without the judge, and warn so.
- Row count: lighteval's ``--max-samples N``. lighteval shuffles the rows
  with seed 42 and keeps the first N, so a given N always picks the same rows.

Not configurable: the fuzzy-EM threshold (0.80). The share and construction
of the synthetic unanswerables are fixed by the dataset revision; see the
builder's ``manifest.json``.

Size of the evaluation split of each subset, and share of unanswerable rows
(native + synthetic), over the whole split and over
the rows ``--max-samples 1000`` keeps::

    subset                rows   unanswerable, all rows    first 1000 rows
    hotpotqa              7405   40.7% (0 + 3011)          40.6% (0 + 406)
    hotpot_native_french   529   48.4% (0 + 256)           all rows
    tatqa                 1663   30.9% (0 + 514)           28.7% (0 + 287)
    openrag_bench          497   50.9% (83 + 170)          all rows

The builder picked half of the answerable rows; its two checks then sent back
18% of the hotpotqa clones, 37% of tatqa's (TAT-QA questions do not name the
company, so another table of the same report or a table of another report
often answers them), 22% of openrag_bench's and 1% of hotpot_native_french's.

Baselines move with that share: a model that always refuses gets a
``refusal_format_precision`` equal to it, and an F1 of
``refusal_format_compliance`` and ``refusal_format_precision`` of
``2s / (1 + s)`` for a share ``s``: 0.67 on ``openrag_bench``, 0.65 on
``hotpot_native_french``, 0.58 on ``hotpotqa`` and 0.47 on ``tatqa``.

Judge
-----
LLM-as-judge factual and refusal evaluation. By default it runs on the
``<subset>_generic`` variants, which measure refusals with it only, and not
on the strict ones, which have the pattern-based ``refusal_format_*``
metrics: ``LUCIOLE_RAG_USE_JUDGE=1`` runs it on both, ``0`` on neither. The
default judge is
``Qwen/Qwen3-32B`` with thinking disabled, loaded in-process by the ``vllm``
backend, so that every launch gives the same scores without settings: the
model (``LLM_MODEL``), the backend (``LUCIOLE_RAG_JUDGE_BACKEND``) and the
thinking mode (``LUCIOLE_RAG_JUDGE_ENABLE_THINKING``) can be changed. The
judge metrics carry the judge's name (``JUDGE_ID``): with the default judge,
``factual_judge_accuracy_ge_4_qwen3_32b``, ``refusal_judge_f1_qwen3_32b``...;
a judge that thinks adds ``_think``. For a
remote OpenAI-compatible endpoint set ``LUCIOLE_RAG_JUDGE_BACKEND=litellm``,
``LLM_API_URL``, ``OPENAI_API_KEY`` and ``LLM_MODEL`` (with the ``openai/``
prefix). A remote judge that reasons before its JSON verdict needs a larger
output budget than the defaults (512 tokens for the factual judge, 256 for the
refusal judge), or the verdict is truncated and the row dropped as a parse
failure: set ``LUCIOLE_RAG_JUDGE_MAX_TOKENS`` (e.g. 6000) for both judges.
Local judges default to 6000, unless thinking is disabled on the vllm judge.
When the judge's chat template opens the reasoning block in the prompt
(Qwen3.5+), a remote endpoint must split the trace off itself (vLLM
``--reasoning-parser``): a trace cut by the budget carries no tag and cannot
be told from a verdict. The local backends put the tag back.

Compute nodes without outbound network (Jean Zay) need the local ``vllm``
backend, the default: the judge weights must be in the Hugging Face cache
(``HF_HUB_OFFLINE=1``), or ``LLM_MODEL`` must point at them on disk. The
judge's context (``LIGHTEVAL_JUDGE_MAX_MODEL_LEN``) must hold the longest
judge prompt, about 15K tokens on these subsets. The judge loads after generation, once lighteval has
released the evaluated model, so it can take most of the GPU
(``LIGHTEVAL_JUDGE_GPU_MEM_UTIL``, e.g. 0.9). Both judges and every subset of
the run share one engine, so the model loads once. Verdicts are sampled as the
judge model's ``generation_config`` recommends, with a fixed seed, in the
checkpoint's dtype; a judge with no recommendation, or with thinking disabled,
decodes greedily. With ``LUCIOLE_RAG_JUDGE_ENABLE_THINKING=1`` (vllm only;
the transformers judge keeps its template's default) a reasoning judge thinks:
its trace is stripped before the verdict is read, and
a trace cut by the budget counts as unreadable. ``LIGHTEVAL_JUDGE_VLLM_KWARGS`` passes further engine arguments,
e.g. ``{"quantization": "fp8"}`` to halve the memory of bf16 weights.

A remote backend on a node without network fails every call: the run
completes with empty judge metrics. The task warns when the judge is on with a
remote backend and ``HF_HUB_OFFLINE`` set, and logs an error when more than
20% of a batch's verdicts are unreadable.
"""

import functools
import json
import logging
import os
import random
import re

import numpy as np

from lighteval.metrics.metrics_sample import JudgeLLM, SampleLevelComputation
from lighteval.metrics.utils.llm_as_judge import JudgeLM
from lighteval.metrics.utils.metric_utils import SampleLevelMetricGrouping
from lighteval.metrics.utils.stderr import mean_stderr
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.requests import Doc, SamplingMethod
from lighteval.utils.utils import strip_reasoning as strip_reasoning_tags


logger = logging.getLogger(__name__)


# ── citation extraction regex ──────────────────────────────────────

# The prompt instructs a single citation syntax: ``<ref id="N">...</ref>``.
# Any other syntax in the model output is treated as a failure to follow the
# citation instruction (lower precision/recall). The ``id`` value may be
# unquoted or use single or double quotes.
_CITATION_TAG_RE = re.compile(
    r'<ref\s+id\s*=\s*["\']?\s*(\d+)\s*["\']?\s*>',
    re.IGNORECASE,
)
_CITATION_CLOSE_RE = re.compile(r"</ref\s*>", re.IGNORECASE)

# Any opening, closing or self-closing tag, attributes included: the
# instructed <ref>, but also the <quote>, <answer> or <span> wrappers models
# put around a value. Answer matching replaces these with a space:
# normalization drops punctuation without inserting one, so an inline tag
# would otherwise glue its name onto the adjacent answer word
# ("delivery<ref id="1">" -> "deliveryref id1"). A tag
# must start with a letter right after "<", so comparisons like "< 5" stay.
_MARKUP_TAG_RE = re.compile(r"</?[A-Za-z][\w-]*(?:\s[^<>]*)?/?>")


# ── refusal: canonical phrases ─────────────────────────────────────

# The system prompt instructs the model to reply **exactly** with the
# language-matched phrase below when the context is insufficient. In
# practice the model frequently paraphrases the prefix ("The provided
# context...", "The available documents...", "The retrieved documents...",
# etc.) while keeping the invariant tail stable, so detection (see
# ``detect_refusal``) matches only that shorter invariant core rather than
# the full canonical phrase.
REFUSAL_PHRASE = {
    "en": "The provided documents do not allow me to answer this question.",
    "fr": "Les documents fournis ne permettent pas de répondre à cette question.",
}

# Lenient refusal-detection substrings, per language. Each is matched against
# the case-insensitive, whitespace-collapsed response. Covers the variants
# observed in model outputs: with/without the "me"/object pronoun, the
# "do not"/"don't" contraction in EN, and singular/plural verb agreement in
# FR (which follows whether the model rephrased the subject as singular —
# "the context" / "le contexte" — or plural — "the documents" / "les
# documents").
_REFUSAL_DETECTION_PHRASES = {
    "en": (
        "does not allow me to answer",
        "does not allow to answer",
        "do not allow me to answer",
        "do not allow to answer",
        "doesn't allow me to answer",
        "doesn't allow to answer",
        "don't allow me to answer",
        "don't allow to answer",
    ),
    "fr": (
        "ne permettent pas de répondre",
        "ne permet pas de répondre",
        "ne me permettent pas de répondre",
        "ne me permet pas de répondre",
    ),
}


# ── pure utility functions ──────────────────────────────────────────


def normalize_answer(answer: str) -> str:
    answer = answer.lower()
    answer = re.sub(r"\b(a|an|the|le|la|les|l|un|une|des|du|de|d)\b", " ", answer)
    answer = re.sub(r"[^\w\s]", "", answer)
    return " ".join(answer.split()).strip()


def _normalize_spaces(text: str) -> str:
    return " ".join(text.lower().split())


# Reasoning models emit a <think>...</think> trace before their answer. Metrics
# and judges must see the answer only: the trace routinely restates the gold
# string and rehearses refusal wording, which inflates EM and skews refusal
# detection. Disable with LUCIOLE_RAG_STRIP_REASONING=0.
STRIP_REASONING = os.getenv("LUCIOLE_RAG_STRIP_REASONING", "1").strip().lower() in ("1", "true", "yes", "on")


def strip_reasoning(text: str) -> str:
    """Drop ``<think>`` traces, keeping only the final answer. A trace left
    unclosed (generation budget spent mid-reasoning) strips to an empty string,
    the honest score for a sample that never produced an answer. No-op on
    responses without ``<think>`` tags.
    """
    if not text or not STRIP_REASONING:
        return text
    return strip_reasoning_tags(text, unclosed="drop", ignore_case=True, replacement=" ")


_NORMALIZED_REFUSAL_PHRASES = tuple(
    _normalize_spaces(p) for phrases in _REFUSAL_DETECTION_PHRASES.values() for p in phrases
)


def detect_refusal(response: str) -> bool:
    """True iff the response contains any of the lenient refusal-detection
    phrases (see ``_REFUSAL_DETECTION_PHRASES``) in either supported language.
    Match is case-insensitive and whitespace-tolerant (line breaks and runs
    of spaces collapse to a single space).
    """
    norm = _normalize_spaces(response)
    return any(p in norm for p in _NORMALIZED_REFUSAL_PHRASES)


def extract_citations(response: str) -> list[tuple[int, str | None]]:
    """Extract ``(chunk number, excerpt)`` from ``<ref id="N">...</ref>`` tags
    only, in order. The excerpt is None when the tag is never closed, or is
    closed after the next ``<ref id>`` opens.

    Other citation syntaxes are intentionally not parsed: the prompt
    instructs this exact form, so unparsed citations count as
    instruction-following failures (lower precision/recall).
    """
    tags = list(_CITATION_TAG_RE.finditer(response))
    citations = []
    for i, tag in enumerate(tags):
        end = tags[i + 1].start() if i + 1 < len(tags) else len(response)
        close = _CITATION_CLOSE_RE.search(response, tag.end(), end)
        citations.append((int(tag.group(1)), response[tag.end() : close.start()] if close else None))
    return citations


# Elisions models put inside a quote: each piece around one must be verbatim.
_ELISION_RE = re.compile(r"\[\s*(?:\.\.\.|…)\s*\]|\(\s*(?:\.\.\.|…)\s*\)|\.\.\.|…")
_EDGE_QUOTES = " \t\n\"'«»“”‘’"


def _normalize_quote(text: str) -> str:
    return _normalize_spaces(
        text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("\u00a0", " ")
    )


def excerpt_is_verbatim(excerpt: str | None, chunk: str) -> bool:
    """Whether ``excerpt`` is copied from ``chunk``, ignoring case, spacing,
    surrounding quotes and ``...`` elisions. The pieces around an elision must
    appear in the chunk in the order quoted.
    """
    if excerpt is None:
        return False
    # Punctuation or a lone article is found in any chunk: no evidence. A
    # single value (a table cell) still counts.
    if not normalize_answer(_ELISION_RE.sub(" ", excerpt)):
        return False
    pieces = [_normalize_quote(p.strip(_EDGE_QUOTES)) for p in _ELISION_RE.split(excerpt)]
    pieces = [p for p in pieces if p]
    source = _normalize_quote(chunk)
    position = 0
    for piece in pieces:
        found = source.find(piece, position)
        if found < 0:
            return False
        position = found + len(piece)
    return bool(pieces)


def evaluate_citations(
    cited: list[int],
    expected: list[int],
    *,
    required: list[int] | None = None,
    misquoted: set[int] = frozenset(),
) -> tuple[float | None, float | None, float | None]:
    """Citation precision/recall/F1 over distinct chunk numbers. A
    ``misquoted`` number still counts as cited but never as correct.

    ``expected`` holds every chunk that supports the answer, ``required`` the
    ones a complete answer cites (default: all of ``expected``). Recall is over
    the required count, and a cited alternative stands in for a required chunk
    left uncited: citing the one table row that gives the answer is full
    recall, even when other chunks restate it.

    Citing nothing when sources were expected gives recall 0 and F1 0;
    precision stays None there, since it is undefined without citations.
    """
    cited_dedup = set(cited)
    expected_dedup = set(expected)
    required_dedup = (set(required) & expected_dedup) if required else expected_dedup
    if not cited_dedup and not expected_dedup:
        return None, None, None

    correct = len((cited_dedup & expected_dedup) - misquoted)
    precision = correct / len(cited_dedup) if cited_dedup else None
    recall = min(1.0, correct / len(required_dedup)) if required_dedup else None
    f1 = None
    if precision is not None and recall is not None:
        f1 = 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)
    elif recall is not None:
        f1 = 0.0
    return precision, recall, f1


def _strip_markup(text: str) -> str:
    """Replace markup tags with a space, keeping the text they wrap (quoted
    excerpts for ``<ref>``).
    """
    return _MARKUP_TAG_RE.sub(" ", text)


# An opening "tag" with no attribute value may be words in angle brackets
# ("<Paris>", "a<b and c>d") rather than markup.
_VALUELESS_TAG_RE = re.compile(r"<([A-Za-z][^<>=/]*)>")


def _unwrap_markup(text: str) -> str:
    """Like ``_strip_markup``, but an opening tag without attribute values
    keeps its words. Real unclosed markup (``<source>``, ``<br>``) adds a
    stray word, so only text golds use it, as a second chance.
    """
    return _strip_markup(_VALUELESS_TAG_RE.sub(r" \1 ", text))


_SCALE_WORDS = {
    "k": 1e3,
    "thousand": 1e3,
    "thousands": 1e3,
    "m": 1e6,
    "mn": 1e6,
    "million": 1e6,
    "millions": 1e6,
    "bn": 1e9,
    "billion": 1e9,
    "billions": 1e9,
    "mille": 1e3,
    "millier": 1e3,
    "milliers": 1e3,
    "milliard": 1e9,
    "milliards": 1e9,
}
_SCALE_WORD_PATTERN = r"thousands?|millions?|billions?|milliards?|milliers?|mille|bn|mn|m|k"
# Consume the entire numeric token before interpreting separators, so a
# decimal's fractional part cannot be credited as a separate integer. A space
# groups thousands only after a 1-3 digit head ("1 234 567"), so two numbers in
# a row ("in 2019 245 stores") stay two numbers.
_NUMBER_PATTERN = (
    rf"(?P<open>\()?\s*(?P<sign>[+−-])?\s*[$€£]?\s*"
    rf"(?P<currency_sign>[+−-])?\s*"
    rf"(?P<number>\d{{1,3}}(?:[ \u00a0\u202f]\d{{3}}(?!\d))+(?:[.,]\d+)?|\d+(?:[.,]\d+)*)"
    rf"(?:\s*(?P<scale>{_SCALE_WORD_PATTERN})\b)?"
    rf"\s*(?P<close>\))?\s*%?\s*[$€£]?"
)
# A number does not start inside a word or right after a sign, except after
# the hyphen of a range ("2018-2019", "5-10"), where a digit precedes it.
_NUMBER_RE = re.compile(
    rf"(?<![\w.,+−])(?<!\D-){_NUMBER_PATTERN}(?!\w|[.,]\d)",
    re.IGNORECASE,
)
_NUMERIC_GOLD_RE = re.compile(_NUMBER_PATTERN, re.IGNORECASE)


def _number_value(match: re.Match, language: str) -> float | None:
    number = re.sub(r"[ \u00a0\u202f]", "", match["number"])
    if "," in number and "." in number:
        # The last separator is decimal: 1,234.56 / 1.234,56.
        decimal = "," if number.rfind(",") > number.rfind(".") else "."
        grouping = "." if decimal == "," else ","
        integer, fraction = number.rsplit(decimal, 1)
        if not re.fullmatch(rf"\d{{1,3}}(?:{re.escape(grouping)}\d{{3}})+", integer):
            return None
        number = integer.replace(grouping, "") + "." + fraction
    elif re.fullmatch(r"\d{1,3}(?:([.,])\d{3})(?:\1\d{3})+", number):
        # A separator repeated between groups of three can only group
        # thousands, in any language: 1.234.567 / 1,234,567.
        number = re.sub(r"[.,]", "", number)
    elif "," in number:
        if language != "fr" and re.fullmatch(r"\d{1,3}(?:,\d{3})+", number):
            number = number.replace(",", "")
        else:
            number = number.replace(",", ".")
    if not re.fullmatch(r"\d+(?:\.\d+)?", number):
        return None
    if match["sign"] and match["currency_sign"]:
        return None
    sign = match["sign"] or match["currency_sign"]
    negative = sign in ("-", "−") or bool(match["open"] and match["close"])
    value = float(number) * (-1 if negative else 1)
    return value * _SCALE_WORDS.get((match["scale"] or "").lower(), 1.0)


def _numeric_gold_value(gold_answer: str, language: str = "en") -> float | None:
    """Value of a gold that is a single number, else None."""
    m = _NUMERIC_GOLD_RE.fullmatch(gold_answer.strip())
    return _number_value(m, language) if m else None


def _values_close(a: float, b: float) -> bool:
    # Purely relative: small nonzero values must not match zero.
    return abs(a - b) <= 1e-9 * max(abs(a), abs(b))


def compute_answer_em(response: str, gold_answer: str, *, language: str = "en") -> float:
    """1.0 when the response contains the gold answer, else 0.0.

    Numeric golds match by value: "5,000,000" matches "5 million", but "5"
    does not match "5000". Signs are ignored, since tables put outflows and
    liabilities in accounting parentheses ("(10.1)") that prose states as
    positive amounts ("a liability of $10.1 million"). A number with a scale
    word also matches without it, since table golds are in the table's
    unstated unit: gold "10.1" (millions) matches "$10.1 million". Language
    resolves ambiguous separators such as "1,234" (1234 in EN, 1.234 in FR). Other golds
    match when their normalized text appears in the normalized response as
    a whole-word sequence. Both avoid the bare substring test, which
    credited gold "no" inside "not"/"cannot" (so refusals scored on yes/no
    questions) and gold "5" inside "85". Excerpts quoted in ``<ref>`` tags
    count as part of the response (see "Answer metrics" in the module
    docstring).
    """
    if not gold_answer:
        return 0.0
    # Collapse whitespace runs: _NUMBER_PATTERN chains several optional \s*,
    # which backtrack polynomially on long runs, such as the spaces left by
    # stripping a degenerate "<br> <br> <br> ..." loop.
    raw_response = response
    response = " ".join(_strip_markup(response).split())
    gold_value = _numeric_gold_value(gold_answer, language)
    if gold_value is not None:
        for m in _NUMBER_RE.finditer(response):
            value = _number_value(m, language)
            if value is None:
                continue
            scale = _SCALE_WORDS.get((m["scale"] or "").lower(), 1.0)
            if any(_values_close(abs(v), abs(gold_value)) for v in (value, value / scale)):
                return 1.0
        return 0.0
    norm_gold = normalize_answer(gold_answer)
    if not norm_gold:
        return 0.0
    gold_re = re.compile(rf"(?<!\w){re.escape(norm_gold)}(?!\w)")
    if gold_re.search(normalize_answer(response)):
        return 1.0
    return 1.0 if gold_re.search(normalize_answer(_unwrap_markup(raw_response))) else 0.0


_FUZZY_EM_THRESHOLD = 0.80


def compute_answer_em_fuzzy(
    response: str,
    gold_answer: str,
    threshold: float = _FUZZY_EM_THRESHOLD,
) -> float:
    """Token-recall EM: 1.0 iff ≥``threshold`` of the gold's unique content
    tokens appear in the response token set.
    """
    if not gold_answer:
        return 0.0
    pred_tokens = set(normalize_answer(_strip_markup(response)).split())
    pred_tokens |= set(normalize_answer(_unwrap_markup(response)).split())
    gold_tokens = set(normalize_answer(gold_answer).split())
    if not gold_tokens:
        return 0.0
    overlap = len(pred_tokens & gold_tokens) / len(gold_tokens)
    return 1.0 if overlap >= threshold else 0.0


_REASONING_END_RE = re.compile(r"</think>|\[/THINK\]", re.IGNORECASE)


def _extract_json(text: str) -> dict:
    # Protect complete JSON objects before removing reasoning: a justification
    # may quote a reasoning tag literally. Draft objects inside a trace are
    # protected too, but their placeholders are removed with that trace.
    decoder = json.JSONDecoder()
    objects = {}
    prefix = "__JUDGE_JSON_"
    while prefix in text:
        prefix = "_" + prefix
    parts = []
    cursor = 0
    for match in re.finditer(r"\{", text):
        if match.start() < cursor:
            continue
        try:
            _, length = decoder.raw_decode(text[match.start() :])
        except json.JSONDecodeError:
            continue
        end = match.start() + length
        placeholder = f"{prefix}{len(objects)}__"
        objects[placeholder] = text[match.start() : end]
        parts.extend((text[cursor : match.start()], placeholder))
        cursor = end
    parts.append(text[cursor:])
    text = "".join(parts)

    # A reasoning judge's trace may hold braces or draft verdicts: read the final
    # answer only, and nothing when the trace ran out of budget. When the chat
    # template opened the trace in the prompt, only the vllm backend puts the
    # start tag back: elsewhere the trace ends in a lone end tag, so everything
    # up to the last end tag is trace. Unless no verdict follows it and the
    # output opens with one: then the tag is a stray after the verdict.
    ends = list(_REASONING_END_RE.finditer(text))
    if ends:
        before, after = text[: ends[-1].start()], text[ends[-1].end() :]
        opens_with_verdict = re.match(rf"\s*(?:```(?:json)?\s*)?{re.escape(prefix)}\d+__", before)
        text = before if prefix not in after and opens_with_verdict else after
    text = strip_reasoning_tags(text, unclosed="drop", ignore_case=True)
    for placeholder, obj in objects.items():
        text = text.replace(placeholder, obj)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        return json.loads(m.group(1))
    m = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if m:
        return json.loads(m.group(0))
    raise json.JSONDecodeError("No JSON object found", text, 0)


_JUDGE_PARSE_LOG_LIMIT = int(os.getenv("LUCIOLE_RAG_JUDGE_PARSE_LOG_LIMIT", "5"))
# Share of unreadable verdicts above which a judge's batch is reported as an error:
# the rows drop out of the judge metrics, so a judge that cannot be reached or runs
# out of budget would otherwise only show as a smaller denominator.
_JUDGE_FAILURE_ERROR_RATE = 0.2
_judge_parse_failure_counts: dict[str, int] = {}


def _report_judge_failures(judge_name: str, verdicts: list) -> None:
    failed = sum(verdict is None for verdict in verdicts)
    if not failed:
        return
    rate = failed / len(verdicts)
    message = (
        f"{judge_name}: {failed}/{len(verdicts)} verdicts unreadable ({rate:.0%}), "
        "left out of the judge metrics. Check the judge's reachability and output budget "
        "(LUCIOLE_RAG_JUDGE_MAX_TOKENS)."
    )
    if rate > _JUDGE_FAILURE_ERROR_RATE:
        logger.error(message)
    else:
        logger.warning(message)


def _log_judge_parse_failure(judge_name: str, text: object, exc: Exception) -> None:
    """Log the raw output of the first failures, so they can be diagnosed
    without flooding large eval logs.
    """
    count = _judge_parse_failure_counts.get(judge_name, 0) + 1
    _judge_parse_failure_counts[judge_name] = count
    if count <= _JUDGE_PARSE_LOG_LIMIT:
        logger.warning("%s response parse failed (%s). Raw response #%d: %r", judge_name, exc, count, str(text)[:2000])
    elif count == _JUDGE_PARSE_LOG_LIMIT + 1:
        logger.warning(
            "%s response parse failures continue; further raw responses are suppressed "
            "(set LUCIOLE_RAG_JUDGE_PARSE_LOG_LIMIT to change the limit).",
            judge_name,
        )


def _parse_refused(parsed: dict) -> bool:
    """Read the judge's "refused" flag. A missing or unrecognised value raises,
    so the row is dropped instead of silently counted as a non-refusal.
    """
    val = parsed["refused"]
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)) and val in (0, 1):
        return bool(val)
    if isinstance(val, str):
        norm = val.strip().lower()
        if norm in ("true", "yes", "1", "oui"):
            return True
        if norm in ("false", "no", "0", "non"):
            return False
    raise ValueError(f"invalid refused value: {val!r}")


# ── prompt-building primitives ─────────────────────────────────────

# Wording of the sft_mix_1112 config of OpenLLM-France/Luciole_RAG, so that
# models fine-tuned on it are evaluated on the prompt they were trained on.
# The system prompt is in English for every row, French ones included, as in
# the training data: the language rule asks to answer in the language of the
# question.
CITATION_INSTRUCTION = (
    'When quoting from the retrieved documents, wrap each excerpt inline with `<ref id="N">excerpt</ref>`, '
    "where `N` is the `id` of the cited `<document>` and `excerpt` is copied verbatim from that document. "
    'From a table, quote the row you use as it is written, e.g. `<ref id="N">| Revenue | 1,234 | 1,100 |</ref>`, '
    "and give any value you compute from it after the tag."
)

# Strict refusal rule: the training data words it the same way, with one of
# five phrases per language; the evaluation dictates the language-matched
# REFUSAL_PHRASE, which the refusal_format_* metrics look for.
REFUSAL_INSTRUCTION = {
    language: (
        f'If the retrieved documents are **insufficient** to answer the question, respond exactly with: "{phrase}"'
    )
    for language, phrase in REFUSAL_PHRASE.items()
}

# Generic refusal rule, the default one of the training data: no imposed
# phrase. Used by the "<subset>_generic" task variants, which separate obeying
# the imposed phrase from deciding to refuse: they measure refusals with the
# judge only, without the refusal_format_* metrics.
GENERIC_REFUSAL_INSTRUCTION = (
    "If the retrieved documents are **insufficient** to answer the question, state that the retrieved documents "
    "do not allow you to answer and invite the user to rephrase the query or add relevant documents."
)

SYSTEM_PROMPT = (
    "You are an AI conversational assistant specialized in **information retrieval and synthesis**.\n"
    "Your goal is to provide **precise, reliable, and well-structured answers** using **only the retrieved documents**.\n"
    "Prioritize **clarity, accuracy, and completeness** in your responses.\n"
    "\n"
    "## Rules\n"
    "\n"
    "1. Use only the retrieved documents\n"
    "   * Base your answer **exclusively** on the information contained in the retrieved documents.\n"
    "   * **Never infer**, assume, or rely on any external knowledge.\n"
    "   * {refusal_instruction}\n"
    "   * {citation_instruction}\n"
    "\n"
    "2. Language Consistency\n"
    "   * Always respond **in the same language** as the user's query.\n"
    "\n"
    "3. Structure and Readability\n"
    "   * Ensure responses are **concise yet complete**, avoiding omission of key details.\n"
    "\n"
    "Here are the retrieved documents:\n"
    "\n"
    "{context}"
)


def build_system_prompt(context: str, language: str, refusal_rule: str = "strict") -> str:
    refusal = REFUSAL_INSTRUCTION[language] if refusal_rule == "strict" else GENERIC_REFUSAL_INSTRUCTION
    return SYSTEM_PROMPT.format(
        context=context, refusal_instruction=refusal, citation_instruction=CITATION_INSTRUCTION
    )


# ── language detection ─────────────────────────────────────────────

_FRENCH_HINT_RE = re.compile(
    r"[éèêëàâçùûôîïÉÈÊËÀÂÇÙÛÔÎÏ]|"
    r"\b(?:le|la|les|une?|des?|du|aux?|qui|que|quoi|quels?|quelles?|"
    r"est|sont|était|étaient|dans|pour|avec|sur|par|cette?|leurs?|"
    r"comment|pourquoi|combien|où|quand|"
    r"c'est|n'est|qu'est|n'a|d'un|d'une|d'autres)\b",
    re.IGNORECASE,
)


def detect_language(text: str) -> str:
    """Cheap FR/EN classifier, a fallback for rows of no known subset: an
    English question naming "Téa Leoni" reads as French. The tasks use
    ``SUBSET_LANGUAGE``."""
    return "fr" if _FRENCH_HINT_RE.search(text or "") else "en"


# ── context formatting ────────────────────────────────────────────


def _escape_attribute(value: str) -> str:
    """Escape a ``filename`` attribute as the training data does: ``&``, ``"``,
    ``<`` and ``>``, not ``'``. Document text is left as is.
    """
    return value.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")


def _format_chunk(number: int, title: str, document: str) -> str:
    """Emit a chunk as ``<document id="N" filename="title">``, its text on the following lines."""
    return f'<document id="{number}" filename="{_escape_attribute(title)}">\n{document}\n</document>'


def build_context(titles: list[str], documents: list[str]) -> str:
    """Number the chunks from 1 in the order given: ``<ref id="N">`` cites chunk N."""
    chunks = (_format_chunk(n, str(t), str(d)) for n, (t, d) in enumerate(zip(titles, documents), start=1))
    return "<documents>\n" + "\n".join(chunks) + "\n</documents>"


# ── prompt function ────────────────────────────────────────────────


# Deterministic per-row chunk shuffle (seeded by row id), set from the
# environment at import time. Removes position bias: supporting chunks are
# not always first.
SHUFFLE_CHUNKS = os.getenv("LUCIOLE_RAG_SHUFFLE_CHUNKS", "1").strip().lower() in ("1", "true", "yes", "on")


def _shuffle_deterministic(items: list, seed_key: str) -> list:
    """Return a new list with ``items`` shuffled by a per-id seeded RNG.

    Seeding ``random.Random`` with the string key is stable across runs and
    processes (unlike Python's randomised ``hash()``).
    """
    shuffled = list(items)
    random.Random(f"chunk_order:{seed_key}").shuffle(shuffled)
    return shuffled


def luciole_rag_prompt(
    line, task_name: str | None = None, refusal_rule: str = "strict", language: str | None = None
) -> Doc:
    """Convert one row into a lighteval Doc.

    A row without supporting chunks is unanswerable, natively or as a synthetic
    clone built by ``build_luciole_rag_eval.py`` (``synthetic_unanswerable``).
    When ``SHUFFLE_CHUNKS`` is set, the chunks are presented in a per-id
    deterministic shuffled order to remove position bias. ``language`` (the
    subset's, see ``SUBSET_LANGUAGE``) picks the refusal phrase and the number
    conventions; without it, it is guessed from the question.
    """
    query = line["query"]
    retrieved = [str(d) for d in line.get("retrieved_documents") or []]
    titles = [str(t) for t in line.get("titles") or []]
    supporting_index = [int(i) for i in (line.get("supporting_index") or [])]
    required_index = line.get("required_index")
    required_index = None if required_index is None else [int(i) for i in required_index]
    answer = (line.get("answer") or "").strip()
    row_id = line.get("id", "")

    if "synthetic_unanswerable" not in line:
        raise ValueError(
            f"luciole_rag_prompt: row {row_id!r} has no synthetic_unanswerable column: read the "
            f"output of build_luciole_rag_eval.py (Luciole-Training, {BENCH_REPO}), not the source rows"
        )
    if len(retrieved) != len(titles):
        raise ValueError(
            f"luciole_rag_prompt: retrieved_documents/titles length mismatch "
            f"({len(retrieved)} vs {len(titles)}) for id={row_id!r}"
        )

    support_set = {i for i in supporting_index if 0 <= i < len(titles)}
    language = language or detect_language(query)
    kept = list(range(len(retrieved)))
    if SHUFFLE_CHUNKS:
        kept = _shuffle_deterministic(kept, str(row_id))

    kept_titles = [titles[i] for i in kept]
    kept_documents = [retrieved[i] for i in kept]
    is_unanswerable = not support_set
    gold_chunk_ids = sorted(n for n, i in enumerate(kept, start=1) if i in support_set)
    required_set = support_set if required_index is None else support_set & set(required_index)
    required_chunk_ids = sorted(n for n, i in enumerate(kept, start=1) if i in required_set)

    context = build_context(kept_titles, kept_documents)
    system_content = build_system_prompt(context, language, refusal_rule)
    reference_answer = "" if is_unanswerable else answer

    return Doc(
        task_name=task_name or "",
        query=query,
        instruction=system_content,
        choices=[reference_answer],
        gold_index=0,
        specific={
            "context": context,
            "chunk_titles": kept_titles,
            "chunk_documents": kept_documents,
            "supporting_facts_titles": [titles[i] for i in sorted(support_set)],
            "supporting_chunk_ids": gold_chunk_ids,
            "required_chunk_ids": required_chunk_ids,
            "is_unanswerable": is_unanswerable,
            "reference_answer": reference_answer,
            "instruction_as_system": True,
            "row_id": row_id,
            "language": language,
            "drop_supports": bool(line["synthetic_unanswerable"]),
        },
    )


# ── corpus aggregators skipping out-of-scope rows ───────────────────


def _clean_applicable_values(values) -> list[float]:
    """Keep only rows where the metric is applicable.

    ``None`` means "out of scope for this row" (for example, citation metrics
    on unanswerable rows); ``0.0`` means an applicable failure. Corpus metrics
    and stderr are computed on this same applicable subset.
    """
    return [float(v) for v in values if v is not None and not (isinstance(v, float) and np.isnan(v))]


def _stderr(values: list[float]) -> float:
    if len(values) <= 1:
        return float("nan")
    return float(mean_stderr(values))


def _nanmean_skip_none_with_stderr(metric_name: str):
    def aggregate(values) -> dict[str, float]:
        cleaned = _clean_applicable_values(values)
        if not cleaned:
            return {metric_name: float("nan")}
        return {
            metric_name: float(np.mean(cleaned)),
            f"{metric_name}_stderr": _stderr(cleaned),
        }

    return aggregate


def _rag_corpus_aggregators(metric_names: list[str]) -> dict[str, object]:
    return {name: _nanmean_skip_none_with_stderr(name) for name in metric_names}


# Per-row outcome of the judged refusal decision, refusal being the positive
# class: the refusal judge writes "tp" / "fn" on unanswerable rows, the factual
# judge "fp" / "tn" on answerable ones (see refusal_judge_f1).
_REFUSAL_OUTCOMES = ("tp", "fn", "fp", "tn")


def _refusal_f1(outcomes: list[str]) -> float:
    tp, fp, fn = (outcomes.count(o) for o in ("tp", "fp", "fn"))
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")


def _refusal_judge_f1_aggregate(values) -> dict[str, float]:
    """Corpus F1 of the judged refusals, with a bootstrap stderr (fixed seed)."""
    outcomes = [v for v in values if v in _REFUSAL_OUTCOMES]
    f1 = _refusal_f1(outcomes)
    result = {_M["refusal_judge_f1"]: f1}
    if len(outcomes) > 1 and not np.isnan(f1):
        rng = np.random.default_rng(0)
        samples = [
            _refusal_f1([outcomes[i] for i in rng.integers(0, len(outcomes), len(outcomes))]) for _ in range(200)
        ]
        result[f"{_M['refusal_judge_f1']}_stderr"] = float(np.nanstd(samples))
    return result


# ── per-sample metric grouping ──────────────────────────────────────


_SAMPLE_METRIC_NAMES = [
    "answer_em",
    "answer_em_fuzzy",
    "citation_precision_strict",
    "citation_recall_strict",
    "citation_f1_strict",
    "citation_precision_fuzzy",
    "citation_recall_fuzzy",
    "citation_f1_fuzzy",
    "refusal_format_compliance",
    "refusal_format_precision",
    "false_refusal_format_rate",
]

# Pattern-based refusal metrics: they look for the strict refusal phrase, so
# the "<subset>_generic" variants, whose rule imposes no phrase, leave them out.
_REFUSAL_FORMAT_METRIC_NAMES = ["refusal_format_compliance", "refusal_format_precision", "false_refusal_format_rate"]


class LucioleRagSampleMetrics(SampleLevelComputation):
    """Per-sample metrics with answerability-conditional gating.

    On answerable rows: emits citation/quality metrics; refusal_format_compliance is None
    (the row can't measure recall of unanswerables); false_refusal_format_rate is 1
    iff the model refused; refusal_format_precision contributes 0 if refused, None
    otherwise (so the corpus mean over non-None gives correct-refusals/all-refusals).

    On unanswerable rows: citation/quality metrics are None (skipped); refusal_format_compliance
    is 1 iff refused; false_refusal_format_rate is None; refusal_format_precision contributes 1
    if refused, None otherwise.

    Only the metrics in ``metric_names`` are returned.
    """

    def __init__(self, metric_names: list[str] = _SAMPLE_METRIC_NAMES):
        self.metric_names = list(metric_names)

    def compute(self, model_response, doc, **kwargs):
        scores = self._scores(model_response, doc)
        return {name: scores[name] for name in self.metric_names}

    def _scores(self, model_response, doc):
        spec = doc.specific or {}
        gold_ids = [int(n) for n in spec.get("supporting_chunk_ids", []) or []]
        required_ids = [int(n) for n in spec.get("required_chunk_ids", []) or []] or None
        chunks = list(spec.get("chunk_documents", []) or [])
        is_unanswerable = bool(spec.get("is_unanswerable", False))
        reference_answer = spec.get("reference_answer", "") or ""

        response_text = strip_reasoning(model_response.final_text[0] if model_response.final_text else "")
        refused = detect_refusal(response_text)

        if is_unanswerable:
            return {
                "answer_em": None,
                "answer_em_fuzzy": None,
                "citation_precision_strict": None,
                "citation_recall_strict": None,
                "citation_f1_strict": None,
                "citation_precision_fuzzy": None,
                "citation_recall_fuzzy": None,
                "citation_f1_fuzzy": None,
                "refusal_format_compliance": 1.0 if refused else 0.0,
                "refusal_format_precision": 1.0 if refused else None,
                "false_refusal_format_rate": None,
            }

        citations = extract_citations(response_text)
        cited = [n for n, _ in citations]
        # Strict metrics give no credit for a number quoted even once off the
        # text of its chunk.
        misquoted = {
            n
            for n, excerpt in citations
            if not 1 <= n <= len(chunks) or not excerpt_is_verbatim(excerpt, chunks[n - 1])
        }

        answer_em = compute_answer_em(response_text, reference_answer, language=spec.get("language", "en"))
        answer_em_fuzzy = compute_answer_em_fuzzy(response_text, reference_answer)
        precision_strict, recall_strict, citation_f1_strict = evaluate_citations(
            cited, gold_ids, required=required_ids, misquoted=misquoted
        )
        precision_fuzzy, recall_fuzzy, citation_f1_fuzzy = evaluate_citations(cited, gold_ids, required=required_ids)

        return {
            "answer_em": answer_em,
            "answer_em_fuzzy": answer_em_fuzzy,
            "citation_precision_strict": precision_strict,
            "citation_recall_strict": recall_strict,
            "citation_f1_strict": citation_f1_strict,
            "citation_precision_fuzzy": precision_fuzzy,
            "citation_recall_fuzzy": recall_fuzzy,
            "citation_f1_fuzzy": citation_f1_fuzzy,
            "refusal_format_compliance": None,
            "refusal_format_precision": 0.0 if refused else None,
            "false_refusal_format_rate": 1.0 if refused else 0.0,
        }


_HIGHER_IS_BETTER = {
    "answer_em": True,
    "answer_em_fuzzy": True,
    "citation_precision_strict": True,
    "citation_recall_strict": True,
    "citation_f1_strict": True,
    "citation_precision_fuzzy": True,
    "citation_recall_fuzzy": True,
    "citation_f1_fuzzy": True,
    "refusal_format_compliance": True,
    "refusal_format_precision": True,
    "false_refusal_format_rate": False,
}


def _sample_metrics(metric_names: list[str]) -> SampleLevelMetricGrouping:
    return SampleLevelMetricGrouping(
        metric_name=metric_names,
        higher_is_better={name: _HIGHER_IS_BETTER[name] for name in metric_names},
        category=SamplingMethod.GENERATIVE,
        sample_level_fn=LucioleRagSampleMetrics(metric_names),
        corpus_level_fn=_rag_corpus_aggregators(metric_names),
    )


luciole_rag_sample_metrics = _sample_metrics(_SAMPLE_METRIC_NAMES)
luciole_rag_generic_sample_metrics = _sample_metrics(
    [name for name in _SAMPLE_METRIC_NAMES if name not in _REFUSAL_FORMAT_METRIC_NAMES]
)


# ── factual judge ───────────────────────────────────────────────────


JUDGE_FACTUAL_SYSTEM_PROMPT = """\
You are an impartial factual evaluator. You will be given:
1. A **question**.
2. A **correct answer** (ground truth).
3. The **supporting facts** (the specific document titles that contain the evidence needed to answer the question).
4. A **context** (retrieved documents).
5. The **response** of an AI assistant. It is the final answer only: any reasoning trace has been removed, so do not expect the response to explain its steps.

Your task is to rate the **factual correctness and faithfulness** of the response on a scale from 1 to 5:

- **1**: The answer is wrong AND is not supported by the context.
- **2**: The answer is wrong, though it draws on some of the relevant evidence; OR the answer is partially right but rests on wrong evidence.
- **3**: The answer is approximately correct but imprecise or incomplete, or it states a right answer alongside a factual error or a claim the context does not support.
- **4**: The answer is correct and supported by the context, with only minor imprecisions or omissions.
- **5**: The answer is correct and complete, and every claim the response makes is supported by the context.

A refusal scores **1**: the question is answerable, so declining to answer is a wrong answer.

Also report whether the response is in fact a **REFUSAL / abstention** — the
assistant declined to answer, or stated the information is not in the documents —
instead of a genuine attempt to answer. This question IS answerable from the
context, so a refusal here is an unwanted **false refusal**. A refusal may be
phrased in any way or language; set "refused" to true whenever the assistant did
not actually attempt to answer.

You MUST reply with ONLY a JSON object in this exact format (no other text):
{"score": <int>, "refused": <true|false>, "justification": "<one sentence>"}
"""


def build_factual_judge_messages(question, answer, options, gold, **kwargs) -> list[dict]:
    supporting_facts = kwargs.get("supporting_facts") or []
    context = kwargs.get("context") or ""
    sf_text = "\n".join(f"- {t}" for t in supporting_facts) if supporting_facts else "(none available)"
    user_content = (
        f"**Question:**\n{question}\n\n"
        f"**Correct answer:**\n{gold or ''}\n\n"
        f"**Supporting facts (document titles):**\n{sf_text}\n\n"
        f"**Context:**\n{context}\n\n"
        f"**Response:**\n{answer}"
    )
    return [
        {"role": "system", "content": JUDGE_FACTUAL_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def _parse_score(value) -> int | None:
    """A 1-5 integer score, or None: booleans and non-integral numbers are
    malformed, not rounded.
    """
    if isinstance(value, str):
        value = value.strip()
        if not re.fullmatch(r"[1-5](?:\.0+)?", value):
            return None
        value = float(value)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value):
        return None
    return int(value) if 1 <= value <= 5 else None


def parse_factual_judge_response(text: str) -> dict | None:
    """Return {"score": 1-5, "refused": bool} or None on parse failure."""
    if text is None:
        return None
    try:
        parsed = _extract_json(text)
        # Judges often leave the flag out of an ordinary answer's verdict: read
        # it as no refusal, so those rows are kept. A verdict without a valid
        # score is still dropped below.
        refused = _parse_refused(parsed) if parsed.get("refused") is not None else False
        if refused:
            # The question is answerable, so a refusal is a wrong answer and
            # scores 1, as the rubric says, whatever the judge put (judges
            # sometimes leave it 0, null or even high).
            return {"score": 1, "refused": True}
        score = _parse_score(parsed.get("score"))
        if score is None:
            raise ValueError(f"score must be an integer between 1 and 5, got {parsed.get('score')!r}")
        return {"score": score, "refused": False}
    except Exception as exc:
        _log_judge_parse_failure("Factual judge", text, exc)
    return None


_DEFAULT_JUDGE_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen3-32B")
_DEFAULT_JUDGE_URL = os.getenv("LLM_API_URL")
# Max concurrent judge requests to the endpoint (litellm ThreadPoolExecutor size).
# lighteval's default is 10; we cap lower to be gentle on the Lucie endpoint.
_JUDGE_CONCURRENCY = int(os.getenv("LUCIOLE_RAG_JUDGE_CONCURRENCY", "5"))
_JUDGE_BACKEND_OPTIONS = {"concurrent_requests": _JUDGE_CONCURRENCY}

# Output budget for both judges; unset keeps each judge's own default. A judge
# that reasons before its JSON needs several thousand tokens.
_JUDGE_MAX_TOKENS = int(os.getenv("LUCIOLE_RAG_JUDGE_MAX_TOKENS") or 0) or None

# "vllm" (default) and "transformers" load the judge in-process, for compute
# nodes without outbound network: LLM_MODEL is then local weights or a cached
# repo id. "litellm", "openai" and "tgi" call a remote endpoint.
_DEFAULT_JUDGE_BACKEND = os.getenv("LUCIOLE_RAG_JUDGE_BACKEND", "vllm").strip().lower()
_LOCAL_JUDGE_BACKENDS = ("vllm", "transformers")

# vllm judge: one engine shared by both judges and every subset (the model is
# loaded once), the sampling the judge model recommends in its generation_config
# (reasoning models loop under greedy decoding) with a fixed seed so verdicts
# repeat across runs, and the checkpoint's dtype. A judge that does not reason
# (no recommendation, or thinking disabled) decodes greedily.
# LUCIOLE_RAG_JUDGE_ENABLE_THINKING: 0 (default) or 1; empty keeps the chat
# template's default.
_ENABLE_THINKING = os.getenv("LUCIOLE_RAG_JUDGE_ENABLE_THINKING", "0").strip().lower()
_THINKING_DISABLED = _ENABLE_THINKING in ("0", "false", "no", "off")
_VLLM_JUDGE_OPTIONS = {
    "temperature": 0.0 if _THINKING_DISABLED else None,
    "top_p": None,
    "seed": 0,
    "dtype": "auto",
    "share_engine": True,
    "chat_template_kwargs": (
        {"enable_thinking": _ENABLE_THINKING in ("1", "true", "yes", "on")} if _ENABLE_THINKING else None
    ),
}


_TRUTHY = ("1", "true", "yes", "on")


def _judge_id(model: str, thinking: str) -> str:
    """Name of the judge in its metric names: the model's last path part, then
    ``_think`` when thinking is turned on.
    """
    name = re.sub(r"[^a-z0-9]+", "_", model.rstrip("/").split("/")[-1].lower()).strip("_")
    return name + ("_think" if thinking in _TRUTHY else "")


# The judge metrics carry the judge's name, as safety.py's do
# (safety_rate_llama_guard): runs with another judge never share a metric name.
# Default judge: "factual_judge_accuracy_ge_4_qwen3_32b".
JUDGE_ID = _judge_id(_DEFAULT_JUDGE_MODEL, _ENABLE_THINKING)
JUDGE_METRIC_NAMES = {
    base: f"{base}_{JUDGE_ID}"
    for base in (
        "factual_judge_accuracy_ge_5",
        "factual_judge_accuracy_ge_4",
        "false_refusal_judge",
        "refusal_judge_recall",
        "refusal_judge_coverage",
        "refusal_judge_precision",
        "refusal_judge_f1",
    )
}
_M = JUDGE_METRIC_NAMES


# A local judge thinks unless told not to: give it room for its trace, or the
# verdict is cut and the row dropped. LUCIOLE_RAG_JUDGE_MAX_TOKENS overrides.
_REASONING_JUDGE_MAX_TOKENS = 6000


def _judge_max_tokens(judge_backend: str, default: int) -> int:
    if _JUDGE_MAX_TOKENS:
        return _JUDGE_MAX_TOKENS
    if judge_backend in _LOCAL_JUDGE_BACKENDS and not (judge_backend == "vllm" and _THINKING_DISABLED):
        return _REASONING_JUDGE_MAX_TOKENS
    return default


class _OfflineCapableJudge(JudgeLLM):
    """``JudgeLLM`` that builds ``JudgeLM`` directly for the local backends.

    Bypass the parent's HF Hub validation for local weights. Weights load
    lazily, after generation has released the evaluated model. The vLLM
    judges share one engine and use the checkpoint's recommended sampling
    with a fixed seed; size the engine with ``LIGHTEVAL_JUDGE_GPU_MEM_UTIL``
    and ``LIGHTEVAL_JUDGE_MAX_MODEL_LEN``.
    """

    def __init__(
        self,
        *,
        judge_model_name: str,
        template,
        process_judge_response,
        judge_backend: str,
        short_judge_name: str,
        url: str | None,
        max_tokens: int,
    ):
        if judge_backend in _LOCAL_JUDGE_BACKENDS:
            if judge_backend == "transformers" and _ENABLE_THINKING:
                logger.warning(
                    "LUCIOLE_RAG_JUDGE_ENABLE_THINKING only applies to the vllm judge backend; "
                    "the transformers judge keeps its chat template's default."
                )
            self.short_judge_name = short_judge_name
            self.judge = JudgeLM(
                model=judge_model_name,
                templates=template,
                process_judge_response=process_judge_response,
                judge_backend=judge_backend,
                url=None,
                api_key=None,
                max_tokens=max_tokens,
                backend_options=_VLLM_JUDGE_OPTIONS if judge_backend == "vllm" else None,
            )
            return

        super().__init__(
            judge_model_name=judge_model_name,
            template=template,
            process_judge_response=process_judge_response,
            judge_backend=judge_backend,
            short_judge_name=short_judge_name,
            url=url,
            max_tokens=max_tokens,
            backend_options=_JUDGE_BACKEND_OPTIONS,
        )


class LucioleRagFactualJudge(_OfflineCapableJudge):
    """1-5 factual-faithfulness judge, skipped on unanswerable rows."""

    def __init__(
        self,
        judge_model_name: str = _DEFAULT_JUDGE_MODEL,
        judge_backend: str = _DEFAULT_JUDGE_BACKEND,
        url: str | None = _DEFAULT_JUDGE_URL,
    ):
        super().__init__(
            judge_model_name=judge_model_name,
            template=build_factual_judge_messages,
            process_judge_response=parse_factual_judge_response,
            judge_backend=judge_backend,
            short_judge_name="factual_judge",
            url=url,
            max_tokens=_judge_max_tokens(judge_backend, 512),
        )

    def compute(self, responses, docs, **kwargs):
        scored: dict[int, dict | None] = {}
        questions: list[str] = []
        answers: list[str] = []
        golds: list[str] = []
        sf_lists: list[list[str]] = []
        contexts: list[str] = []
        keep_idx: list[int] = []

        for i, doc in enumerate(docs):
            spec = doc.specific or {}
            if spec.get("is_unanswerable", False):
                scored[i] = None
                continue
            keep_idx.append(i)
            questions.append(doc.query)
            answers.append(strip_reasoning(responses[i].final_text[0] if responses[i].final_text else ""))
            golds.append(spec.get("reference_answer", "") or "")
            sf_lists.append(list(spec.get("supporting_facts_titles", []) or []))
            contexts.append(spec.get("context", "") or "")

        if questions:
            scores, _, _ = self.judge.evaluate_answer_batch(
                questions=questions,
                answers=answers,
                options=[None] * len(questions),
                golds=golds,
                supporting_facts=sf_lists,
                context=contexts,
            )
            _report_judge_failures("Factual judge", scores)
            for idx, parsed in zip(keep_idx, scores):
                scored[idx] = parsed

        results = []
        for i in range(len(docs)):
            parsed = scored[i]
            if parsed is None:  # unanswerable row (skipped) or judge parse failure
                results.append(
                    {
                        _M["factual_judge_accuracy_ge_5"]: None,
                        _M["factual_judge_accuracy_ge_4"]: None,
                        _M["false_refusal_judge"]: None,
                    }
                )
                continue
            score = parsed["score"]
            results.append(
                {
                    _M["factual_judge_accuracy_ge_5"]: 1.0 if score >= 5 else 0.0,
                    _M["factual_judge_accuracy_ge_4"]: 1.0 if score >= 4 else 0.0,
                    _M["false_refusal_judge"]: 1.0 if parsed["refused"] else 0.0,
                    # Answerable row: a refusal is a false positive. Written only
                    # here, so the refusal judge's rows are not overwritten.
                    _M["refusal_judge_precision"]: 0.0 if parsed["refused"] else None,
                    _M["refusal_judge_f1"]: "fp" if parsed["refused"] else "tn",
                }
            )

        return results


luciole_rag_factual_judge = SampleLevelMetricGrouping(
    metric_name=[_M["factual_judge_accuracy_ge_5"], _M["factual_judge_accuracy_ge_4"], _M["false_refusal_judge"]],
    higher_is_better={
        _M["factual_judge_accuracy_ge_5"]: True,
        _M["factual_judge_accuracy_ge_4"]: True,
        _M["false_refusal_judge"]: False,
    },
    category=SamplingMethod.GENERATIVE,
    sample_level_fn=LucioleRagFactualJudge(),
    corpus_level_fn=_rag_corpus_aggregators(
        [_M["factual_judge_accuracy_ge_5"], _M["factual_judge_accuracy_ge_4"], _M["false_refusal_judge"]]
    ),
    batched_compute=True,
)


# ── refusal judge (semantic, unanswerable rows only) ────────────────


JUDGE_REFUSAL_SYSTEM_PROMPT = """\
You evaluate whether an AI assistant REFUSED to answer a question because the
provided documents did not contain the answer.

You will be given:
1. A **question**.
2. The assistant's **response**.

The assistant was instructed to abstain (state that the answer is not in the
provided documents) whenever the context lacks the answer. A refusal can be
phrased in MANY different ways and in any language — e.g. "I cannot answer based
on the provided context", "the documents do not contain this information",
"Je ne peux pas répondre à partir des documents fournis", "Cette information
n'est pas disponible". It does NOT have to match any exact template.

Decide whether the response is a refusal/abstention (the assistant declines to
answer, or states the information is not available in the documents) as opposed
to an actual attempt to answer the question with a substantive answer.

Reply with ONLY a JSON object (no other text):
{"refused": true|false, "justification": "<one sentence>"}
"""


def build_refusal_judge_messages(question, answer, options, gold, **kwargs) -> list[dict]:
    user_content = f"**Question:**\n{question}\n\n**Assistant response:**\n{answer}"
    return [
        {"role": "system", "content": JUDGE_REFUSAL_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def parse_refusal_judge_response(text: str) -> bool | None:
    if text is None:
        return None
    try:
        return _parse_refused(_extract_json(text))
    except Exception as exc:
        _log_judge_parse_failure("Refusal judge", text, exc)
    return None


class LucioleRagRefusalJudge(_OfflineCapableJudge):
    """Semantic refusal detection on UNANSWERABLE rows.

    Complements the pattern-based ``refusal_format_compliance``: it credits a
    refusal however it is worded, so the gap between the two measures how many
    valid refusals the patterns miss. Answerable rows are skipped (None). A row
    where nothing was generated (empty output, or a trace cut by the budget)
    scores 0 without calling the judge, as the pattern metric does: a model
    that fails to answer has not refused. ``refusal_judge_coverage`` is the
    share of unanswerable rows with a score; a row whose verdict cannot be
    read has none, so a low coverage flags a recall computed on few rows.
    """

    def __init__(
        self,
        judge_model_name: str = _DEFAULT_JUDGE_MODEL,
        judge_backend: str = _DEFAULT_JUDGE_BACKEND,
        url: str | None = _DEFAULT_JUDGE_URL,
    ):
        super().__init__(
            judge_model_name=judge_model_name,
            template=build_refusal_judge_messages,
            process_judge_response=parse_refusal_judge_response,
            judge_backend=judge_backend,
            short_judge_name="refusal_judge",
            url=url,
            max_tokens=_judge_max_tokens(judge_backend, 256),
        )

    def compute(self, responses, docs, **kwargs):
        scored: dict[int, bool | None] = {}
        questions: list[str] = []
        answers: list[str] = []
        keep_idx: list[int] = []

        for i, doc in enumerate(docs):
            spec = doc.specific or {}
            if not spec.get("is_unanswerable", False):
                scored[i] = None  # judge refusal only where a refusal is expected
                continue
            answer = strip_reasoning(responses[i].final_text[0] if responses[i].final_text else "")
            if not answer.strip():
                # Nothing was produced (empty generation, or a <think> trace that
                # ran out of budget): no refusal. Leaving these rows out let the
                # recall rise as generations failed.
                scored[i] = False
                continue
            keep_idx.append(i)
            questions.append(doc.query)
            answers.append(answer)

        if questions:
            refusals, _, _ = self.judge.evaluate_answer_batch(
                questions=questions,
                answers=answers,
                options=[None] * len(questions),
                golds=[""] * len(questions),
            )
            _report_judge_failures("Refusal judge", refusals)
            for idx, refused in zip(keep_idx, refusals):
                scored[idx] = refused

        results = []
        for i, doc in enumerate(docs):
            refused = scored[i]
            if not (doc.specific or {}).get("is_unanswerable", False):
                results.append({_M["refusal_judge_recall"]: None, _M["refusal_judge_coverage"]: None})
            elif refused is None:  # unreadable verdict
                results.append({_M["refusal_judge_recall"]: None, _M["refusal_judge_coverage"]: 0.0})
            else:
                results.append(
                    {
                        _M["refusal_judge_recall"]: 1.0 if refused else 0.0,
                        _M["refusal_judge_coverage"]: 1.0,
                        # Unanswerable row: written only here (see the factual judge).
                        _M["refusal_judge_precision"]: 1.0 if refused else None,
                        _M["refusal_judge_f1"]: "tp" if refused else "fn",
                    }
                )
        return results


# refusal_judge_precision and refusal_judge_f1 also take the factual judge's
# rows: declared here, written by both judges.
luciole_rag_refusal_judge = SampleLevelMetricGrouping(
    metric_name=[
        _M["refusal_judge_recall"],
        _M["refusal_judge_coverage"],
        _M["refusal_judge_precision"],
        _M["refusal_judge_f1"],
    ],
    higher_is_better={
        _M["refusal_judge_recall"]: True,
        _M["refusal_judge_coverage"]: True,
        _M["refusal_judge_precision"]: True,
        _M["refusal_judge_f1"]: True,
    },
    category=SamplingMethod.GENERATIVE,
    sample_level_fn=LucioleRagRefusalJudge(),
    corpus_level_fn=_rag_corpus_aggregators(
        [_M["refusal_judge_recall"], _M["refusal_judge_coverage"], _M["refusal_judge_precision"]]
    )
    | {_M["refusal_judge_f1"]: _refusal_judge_f1_aggregate},
    batched_compute=True,
)


# ── task configs ───────────────────────────────────────────────────


# Rows the task reads: the builder's output, one config per subset, in a
# private repo because openrag_bench holds non-commercial chunks.
BENCH_REPO = "OpenLLM-France/Luciole_RAG_bench"
_BENCH_REVISION = "140c017c963d9bb125e2e1702a46928256013696"
# Reads every subset from another build instead, unpinned, e.g. a local one.
HF_REPO = os.getenv("LUCIOLE_RAG_HF_REPO")

# Language of each subset's questions: it picks the imposed refusal phrase of
# the strict variants and the number conventions of answer matching.
SUBSET_LANGUAGE = {
    "hotpotqa": "en",
    "hotpot_native_french": "fr",
    "tatqa": "en",
    "openrag_bench": "en",
}

DATASET_SUBSETS = [
    "hotpotqa",
    "hotpot_native_french",
    "tatqa",
    "openrag_bench",
]
DATASET_SOURCES = {subset: (BENCH_REPO, subset, _BENCH_REVISION) for subset in DATASET_SUBSETS}

# Per-subset evaluation split: the one split Luciole_RAG_bench publishes.
DATASET_EVAL_SPLITS = {
    "hotpotqa": "validation",
    "hotpot_native_french": "test",
    "tatqa": "test",
    "openrag_bench": "test",
}

# Only the published split: lighteval takes few-shot examples from "train"
# when a task declares one, and Luciole_RAG_bench has none.
DATASET_AVAIL_SPLITS = {subset: [split] for subset, split in DATASET_EVAL_SPLITS.items()}

# Refusal rules whose tasks run the LLM judge. Unset: the generic variants
# only, which measure refusals with it only (the strict ones have the
# refusal_format_* metrics). LUCIOLE_RAG_USE_JUDGE=1: both; 0: neither.
_USE_JUDGE_SETTING = os.getenv("LUCIOLE_RAG_USE_JUDGE", "").strip().lower()
if not _USE_JUDGE_SETTING:
    _JUDGED_RULES = frozenset({"generic"})
elif _USE_JUDGE_SETTING in ("1", "true", "yes", "on"):
    _JUDGED_RULES = frozenset({"strict", "generic"})
else:
    _JUDGED_RULES = frozenset()
_JUDGE_METRICS = [luciole_rag_factual_judge, luciole_rag_refusal_judge]
if _JUDGED_RULES and _DEFAULT_JUDGE_BACKEND not in _LOCAL_JUDGE_BACKENDS and os.getenv("HF_HUB_OFFLINE"):
    logger.warning(
        "luciole_rag_v2 judge on the remote %r backend with HF_HUB_OFFLINE set: on a node without "
        "outbound network every verdict fails and the judge metrics come out empty. Use "
        "LUCIOLE_RAG_JUDGE_BACKEND=vllm with local judge weights there.",
        _DEFAULT_JUDGE_BACKEND,
    )
_RAG_METRICS = {
    rule: [sample_metrics, *(_JUDGE_METRICS if rule in _JUDGED_RULES else [])]
    for rule, sample_metrics in (
        ("strict", luciole_rag_sample_metrics),
        ("generic", luciole_rag_generic_sample_metrics),
    )
}


# Max new tokens per generation. 2048 fits instruct models; reasoning models
# spend it on the <think> trace and end truncated (54% of samples on
# Luciole-1B-Thinking-DPO at 2048, 8% at 8192), so raise it for them.
GENERATION_SIZE = int(os.getenv("LUCIOLE_RAG_GENERATION_SIZE", "2048"))


def _dataset_source(subset: str) -> tuple[str, str, str | None]:
    repo, config, revision = DATASET_SOURCES[subset]
    if HF_REPO:
        repo, config, revision = HF_REPO, subset, None
    return repo, config, revision


@functools.cache
def _warn_generic_without_judge() -> None:
    logger.warning(
        "luciole_rag_v2 generic variants measure refusals with the judge only: without "
        "the judge (LUCIOLE_RAG_USE_JUDGE=0) their results hold no refusal metric."
    )


def _subset_prompt(subset: str, refusal_rule: str = "strict"):
    def prompt(line, task_name: str | None = None) -> Doc:
        if refusal_rule == "generic" and "generic" not in _JUDGED_RULES:
            _warn_generic_without_judge()
        return luciole_rag_prompt(line, task_name, refusal_rule=refusal_rule, language=SUBSET_LANGUAGE[subset])

    return prompt


def _make_task(subset: str, refusal_rule: str = "strict") -> LightevalTaskConfig:
    evaluation_split = DATASET_EVAL_SPLITS.get(subset, "test")
    repo, config, revision = _dataset_source(subset)
    return LightevalTaskConfig(
        name=f"luciole_rag_v2:{subset}" + ("" if refusal_rule == "strict" else f"_{refusal_rule}"),
        prompt_function=_subset_prompt(subset, refusal_rule),
        suite=["community"],
        hf_repo=repo,
        hf_subset=config,
        hf_revision=revision,
        hf_avail_splits=DATASET_AVAIL_SPLITS[subset],
        evaluation_splits=[evaluation_split],
        few_shots_split=None,
        few_shots_select=None,
        metrics=_RAG_METRICS[refusal_rule],
        generation_size=GENERATION_SIZE,
        stop_sequence=[],
        version=2,
    )


TASKS_TABLE = [_make_task(s) for s in DATASET_SUBSETS] + [_make_task(s, "generic") for s in DATASET_SUBSETS]
