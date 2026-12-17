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

"""
name:
INCLUDE (multilingual)

dataset:
CohereLabs/include-base-44

abstract:
INCLUDE is a multilingual benchmark of regional/cultural knowledge multiple-choice questions
(4 options) collected from local exams and sources across 44 languages. This implementation
evaluates each language with the CF / MCF / Hybrid multiple-choice formulations and log-likelihood
scoring, per-language and in the language's own script (correct translation literals).

languages:
44 languages (incl. French, German, Spanish, Italian, Portuguese, Dutch, Basque, Chinese, Arabic,
Hindi, Japanese, Korean, Russian, ...)

tags:
multilingual, regional-knowledge, cultural, multiple-choice

paper:
https://arxiv.org/abs/2411.19799

--------------------------------------------------------------------------------------------------
Merged from two prior implementations:
  - OpenLLM-BPI custom_benchmarks/include.py  -> multilingual coverage, CF/MCF/Hybrid formulations,
    the `domain` and `regional_feature` dimensions, `CohereLabs/include-base-44`.
  - community_tasks/filipino_evals.py         -> clean lighteval community style, PMI normalization,
    and passing the *correct* per-language `Language` to the template.
Best of both, with two fixes:
  * OpenLLM's version passed `Language.FRENCH` for every language (wrong translation literals in the
    MCF/Hybrid templates); here each config uses its own `Language`.
  * OpenLLM's version exploded into language x domain x formulation x regional_feature tasks. Here the
    full per-language task (all questions) is the default, and only the `regional_feature` split is
    exposed as explicit variant tasks (agnostic / non_agnostic / culture); the finer `domain` and
    `subject` breakdowns stay as per-sample ``doc.specific`` fields, recovered offline from the
    details.

--------------------------------------------------------------------------------------------------
How to run -- task strings are ``community|include_<code>_<formulation>|<n_fewshot>`` where <code> is
the ISO 639-1 language code (fr, de, es, ...); pass ``--custom-tasks <this file>``:

    French:  community|include_fr_mcf|0   community|include_fr_cf|0   community|include_fr_hybrid|0
    others:  community|include_de_mcf|0   community|include_es_mcf|0   community|include_ar_mcf|0  ...

  Variant:     mcf  -> letters (A/B/C/D) scored by log-likelihood (base-model MCQ)
               cf   -> answer texts scored by log-likelihood
               hybrid
               gen  -> the model GENERATES an answer letter, scored by string matching. This is the
                       INCLUDE paper's instruction-tuned protocol; run it 5-shot (``|5``) to match
                       the paper's main setting, e.g. ``community|include_fr_gen|5``. The letter is
                       read at the start of the answer, else in an explicit conclusion ("la réponse
                       est C"), else from the only option text the answer quotes (see
                       `extract_include_answer`).
  Regional-feature variants: insert the cultural-sensitivity split before the variant suffix, e.g.
  ``community|include_fr_agnostic_mcf|0``, ``community|include_fr_non_agnostic_cf|0``,
  ``community|include_fr_culture_gen|5``. Splits are `agnostic` (region-independent), `culture`
  (culture-specific) and `non_agnostic` (everything but agnostic). The unsuffixed task
  (``include_fr_mcf``) remains the full set ("all").
  Few-shot examples are drawn from the `validation` split; evaluation on `test`. Metrics: `acc`
  (+ token/char/PMI-normalized variants for the log-likelihood forms). Per-sample `doc.specific`
  carries `domain`, `subject`, `regional_feature` (agnostic / region implicit / region explicit /
  culture), `country`, `level` for offline breakdowns.

Note: the log-likelihood forms (mcf/cf/hybrid) follow the lighteval multilingual convention; the
paper itself reports GENERATIVE accuracy (5-shot, or 0-shot chain-of-thought for large models), which
is the ``gen`` variant here.
"""

import re
import unicodedata
from functools import partial

import numpy as np

from lighteval.metrics.dynamic_metrics import LogLikelihoodAccMetric
from lighteval.metrics.metrics_sample import SampleLevelComputation
from lighteval.metrics.normalizations import LogProbCharNorm, LogProbTokenNorm
from lighteval.metrics.utils.metric_utils import SampleLevelMetric, SamplingMethod
from lighteval.models.thinking import DECLARED_REASONING_TAG_PAIRS, THINK_END_TAG, TOGGLED_REASONING_TAG_PAIRS
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.multilingual.utils.task_utils import get_metrics_for_formulation
from lighteval.tasks.requests import Doc
from lighteval.tasks.templates.multichoice import get_mcq_prompt_function
from lighteval.tasks.templates.utils.formulation import (
    CFFormulation,
    HybridFormulation,
    MCFFormulation,
)
from lighteval.utils.language import Language


HF_REPO = "CohereLabs/include-base-44"

FORMULATIONS = [MCFFormulation(), CFFormulation(), HybridFormulation()]

# Regional-feature variants built on the dataset's `regional_feature` column (which labels each
# question agnostic / region implicit / region explicit / culture). Alongside the full per-language
# task (``regional_feature=None`` -> no filter, the "all" default), three cultural-sensitivity splits
# are exposed as their own tasks. `non_agnostic` groups every region/culture-dependent label
# (everything but agnostic).
REGIONAL_FEATURES = ("agnostic", "non_agnostic", "culture")

# dataset config name (language) -> (short ISO 639-1 code used in the task name, lighteval Language).
# The Language drives the template's translation literals; the short code gives names like `include_fr`.
LANGUAGES = {
    "Albanian": ("sq", Language.ALBANIAN),
    "Arabic": ("ar", Language.ARABIC),
    "Armenian": ("hy", Language.ARMENIAN),
    "Azerbaijani": ("az", Language.AZERBAIJANI),
    "Basque": ("eu", Language.BASQUE),
    "Belarusian": ("be", Language.BELARUSIAN),
    "Bengali": ("bn", Language.BENGALI),
    "Bulgarian": ("bg", Language.BULGARIAN),
    "Chinese": ("zh", Language.CHINESE),
    "Croatian": ("hr", Language.CROATIAN),
    "Dutch": ("nl", Language.DUTCH),
    "Estonian": ("et", Language.ESTONIAN),
    "Finnish": ("fi", Language.FINNISH),
    "French": ("fr", Language.FRENCH),
    "Georgian": ("ka", Language.GEORGIAN),
    "German": ("de", Language.GERMAN),
    "Greek": ("el", Language.GREEK),
    "Hebrew": ("he", Language.HEBREW),
    "Hindi": ("hi", Language.HINDI),
    "Hungarian": ("hu", Language.HUNGARIAN),
    "Indonesian": ("id", Language.INDONESIAN),
    "Italian": ("it", Language.ITALIAN),
    "Japanese": ("ja", Language.JAPANESE),
    "Kazakh": ("kk", Language.KAZAKH),
    "Korean": ("ko", Language.KOREAN),
    "Lithuanian": ("lt", Language.LITHUANIAN),
    "Malay": ("ms", Language.MALAY),
    "Malayalam": ("ml", Language.MALAYALAM),
    "Nepali": ("ne", Language.NEPALI),
    "North Macedonian": ("mk", Language.MACEDONIAN),
    "Persian": ("fa", Language.PERSIAN),
    "Polish": ("pl", Language.POLISH),
    "Portuguese": ("pt", Language.PORTUGUESE),
    "Russian": ("ru", Language.RUSSIAN),
    "Serbian": ("sr", Language.SERBIAN),
    "Spanish": ("es", Language.SPANISH),
    "Tagalog": ("tl", Language.TAGALOG),
    "Tamil": ("ta", Language.TAMIL),
    "Telugu": ("te", Language.TELUGU),
    "Turkish": ("tr", Language.TURKISH),
    "Ukrainian": ("uk", Language.UKRAINIAN),
    "Urdu": ("ur", Language.URDU),
    "Uzbek": ("uz", Language.UZBEK),
    "Vietnamese": ("vi", Language.VIETNAMESE),
}

# Extra per-sample fields kept on `doc.specific` for offline breakdowns (domain / cultural analysis).
_META_FIELDS = ("domain", "subject", "regional_feature", "country", "level")


def _adapter(line):
    return {
        "question": line["question"].strip(),
        "choices": [line["option_a"], line["option_b"], line["option_c"], line["option_d"]],
        "gold_idx": int(line["answer"]),  # `answer` is already a 0-based index into the options
    }


def _make_prompt_fn(language, formulation):
    base_fn = get_mcq_prompt_function(language, _adapter, formulation=formulation)

    def prompt_fn(line, task_name: str = None):
        doc = base_fn(line, task_name)
        if isinstance(doc, Doc):
            doc.specific = {**(doc.specific or {}), **{field: line.get(field) for field in _META_FIELDS}}
        return doc

    return prompt_fn


def _regional_filter(line, feature):
    """``hf_filter`` predicate selecting one cultural-sensitivity split (see REGIONAL_FEATURES)."""
    regional_feature = line.get("regional_feature")
    if feature == "agnostic":
        return regional_feature == "agnostic"
    if feature == "culture":
        return regional_feature == "culture"
    # "non_agnostic": every region/culture-dependent question (everything but agnostic)
    return regional_feature != "agnostic"


def _regional_name(code, feature):
    """``include_fr`` or, for a regional variant, ``include_fr_agnostic``."""
    return f"include_{code}_{feature}" if feature else f"include_{code}"


def _regional_filter_kwargs(feature):
    return {"hf_filter": partial(_regional_filter, feature=feature)} if feature else {}


def _make_task(language_name, code, language, formulation, regional_feature=None):
    return LightevalTaskConfig(
        name=f"{_regional_name(code, regional_feature)}_{formulation.name.lower()}",
        suite=["community"],
        prompt_function=_make_prompt_fn(language, formulation),
        hf_repo=HF_REPO,
        hf_subset=language_name,
        hf_avail_splits=["test", "validation"],
        evaluation_splits=["test"],
        few_shots_split="validation",
        few_shots_select="sequential",
        generation_size=-1,
        metrics=get_metrics_for_formulation(
            formulation,
            [
                LogLikelihoodAccMetric(normalization=LogProbTokenNorm()),
                LogLikelihoodAccMetric(normalization=LogProbCharNorm()),
            ],
        ),
        stop_sequence=["\n"],
        version=0,
        **_regional_filter_kwargs(regional_feature),
    )


# --------------------------------------------------------------------------------------------------
# Generative variant (``include_<code>_gen``) — the INCLUDE paper's instruction-tuned protocol:
# the model generates an answer letter (5-shot, or 0-shot) and it is scored by string matching.
# Run few-shot with ``|5`` (the paper's main setting) using the `validation` split.
# --------------------------------------------------------------------------------------------------
_LETTERS = "ABCD"


def _generative_prompt_fn(line, task_name: str = None):
    options = [line["option_a"], line["option_b"], line["option_c"], line["option_d"]]
    body = "\n".join(f"{letter}. {opt}" for letter, opt in zip(_LETTERS, options))
    query = f"{line['question'].strip()}\n{body}\nAnswer with the letter of the correct option (A, B, C, or D)."
    # The choices are the letters, so that the few-shot examples answer with the letter, as the
    # instruction asks; the option texts are kept for reading the generated answers.
    return Doc(
        task_name=task_name,
        query=query,
        choices=list(_LETTERS),
        gold_index=int(line["answer"]),
        specific={**{field: line.get(field) for field in _META_FIELDS}, "options": options},
    )


def _norm(text) -> str:
    text = unicodedata.normalize("NFD", str(text))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = re.sub(r"[^\w\s]", " ", text.lower(), flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


# Ends of a reasoning, in case the answer still contains one (the backends normally remove it).
_REASONING_END_TAGS = (THINK_END_TAG, *(end for _, end in DECLARED_REASONING_TAG_PAIRS + TOGGLED_REASONING_TAG_PAIRS))
# Markdown or brackets that may wrap a letter: "**B**", "(B)", "[B]", "## B".
_WRAP = r"(?:\*\*|__|\(|\[|#+)"
# What may follow an answer letter. A letter followed by a lowercase word is a word, not an answer:
# "A priori", "A et C sont vraies", "the answer is a bit tricky".
_AFTER_LETTER = r"(?:\*\*|__|\)|\]|»|\"|\.|,|;|:|!|\s*$|\s*\n|[ \t]+(?![a-zà-ÿ]))"
# 1) The answer starts with the letter: "B", "B. text", "**B**", "(B)", "B\n\nExplication : ...".
_START_LETTER = re.compile(rf"^(?:{_WRAP}|\s)*([A-D]){_AFTER_LETTER}")
_START_LOWER_LETTER = re.compile(rf"^(?:{_WRAP}|\s)*([a-d])(?:\*\*|__|\)|\]|\.|:|\s*$)")
# 2) The answer ends with a line holding only the letter: "...\n\n**C.**" (e.g. after a reasoning).
#    Not when that line ends an enumeration of the options ("A. text\nB. text\nC."), cut by the budget.
_LINE_LETTER = re.compile(rf"^(?:{_WRAP}|\s)*([A-D])(?:\*\*|__|\)|\]|\.|:)*\s*$")
_OPTION_LINE = re.compile(rf"^(?:{_WRAP}|\s|-|\*)*[A-D](?:\*\*|__)?[.):]")
# 3) A conclusion: "La bonne réponse est donc D", "Réponse finale : **A.**", "la réponse devrait être A",
#    "The correct answer is **C. text**", "Answer: B", "I'll go with A", "la lettre B". The last one is
#    taken (it follows any reasoning).
_ARTICLE = r"(?:(?:donc|alors|bien|clairement|probablement|plutôt|thus|therefore|clearly|probably|likely)\s+)*(?:la\s+|l'|the\s+|option\s+|lettre\s+|letter\s+)?"
_ANSWER_IS_LETTER = re.compile(
    r"(?:r[ée]ponse|answer|option|choix|choice)\b[^.\n:]{0,40}?"
    r"(?:\b(?:est|is|serait|sera|devrait\s+être|should\s+be|would\s+be|will\s+be)\b|:|：)"
    rf"\s*{_WRAP}*\s*{_ARTICLE}{_WRAP}*\s*([A-Da-d]){_AFTER_LETTER}",
    re.IGNORECASE,
)
_CHOSEN_LETTER = re.compile(
    r"\b(?:lettre|letter|go\s+with|choose|choisis|opte\s+pour)\s+(?:la\s+|l'|the\s+|option\s+)?"
    rf"{_WRAP}*([A-D]){_AFTER_LETTER}"
)
# 4) "La phrase correcte est **D**", "The false proposition is **D. text**" (capital letter only).
_IS_LETTER = re.compile(
    rf"\b(?:est|is)\s*:?\s*(?:la\s+|l'|the\s+|option\s+|lettre\s+|letter\s+)?{_WRAP}*\s*([A-D]){_AFTER_LETTER}"
)


_OPTION_MARK = re.compile(r"(?:^|\s)([A-D])[.)]\s")


def _last_line_letter(text: str):
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines or (len(lines) > 1 and _OPTION_LINE.match(lines[-2])):
        return None
    return _LINE_LETTER.match(lines[-1])


def extract_include_answer(text: str, choices: list[str]) -> int | None:
    """Index of the option chosen by a generated answer, or None if it cannot be read.

    The answer letter is read where models write it: at the start of the answer (most models write
    the letter, then possibly an explanation), else on its last line, else in its last explicit
    conclusion ("la réponse est C"). Failing that, the answer is matched to the option text it
    quotes, if it quotes only one (and does not list the options).
    """
    for tag in _REASONING_END_TAGS:
        if tag in text:
            text = text.rsplit(tag, 1)[-1]
    text = text.strip()
    match = _START_LETTER.match(text) or _START_LOWER_LETTER.match(text) or _last_line_letter(text)
    if match is None:
        # Option texts are masked, so that an option quoted in the answer is not read as a conclusion
        # (e.g. the option "Réponse A : aucune des réponses n'est correcte").
        masked = text
        for choice in sorted((str(c).strip() for c in choices), key=len, reverse=True):
            if len(choice) >= 4:
                masked = masked.replace(choice, " ")
        conclusions = sorted(
            [*_ANSWER_IS_LETTER.finditer(masked), *_CHOSEN_LETTER.finditer(masked)], key=lambda m: m.start()
        )
        conclusions = conclusions or list(_IS_LETTER.finditer(masked))
        match = conclusions[-1] if conclusions else None
    if match is not None:
        return _LETTERS.index(match.group(1).upper())
    if len(set(_OPTION_MARK.findall(text))) >= 2:
        return None  # the answer lists the options (e.g. a restatement of the question), it does not choose
    pred = _norm(text)
    options = [_norm(choice) for choice in choices]
    exact = [i for i, option in enumerate(options) if option and option == pred]
    if len(exact) == 1:
        return exact[0]
    quoted = [
        i for i, option in enumerate(options) if option and re.search(rf"(?<!\w){re.escape(option)}(?!\w)", pred)
    ]
    return quoted[0] if len(quoted) == 1 else None


class IncludeGenerativeMatch(SampleLevelComputation):
    """Score a generated answer: 1 if the option it chooses (see `extract_include_answer`) is the gold one."""

    def compute(self, model_response, doc, **kwargs) -> float:
        text = ""
        for attr in ("final_text", "text"):
            seq = getattr(model_response, attr, None)
            if seq:
                text = seq[0]
                break
        gold_idx = doc.gold_index if isinstance(doc.gold_index, int) else doc.gold_index[0]
        return 1.0 if extract_include_answer(text, doc.specific["options"]) == gold_idx else 0.0


include_generative_metric = SampleLevelMetric(
    metric_name="acc",
    sample_level_fn=IncludeGenerativeMatch(),
    category=SamplingMethod.GENERATIVE,
    corpus_level_fn=np.mean,
    higher_is_better=True,
)


def _make_generative_task(language_name, code, regional_feature=None):
    return LightevalTaskConfig(
        name=f"{_regional_name(code, regional_feature)}_gen",
        suite=["community"],
        prompt_function=_generative_prompt_fn,
        hf_repo=HF_REPO,
        hf_subset=language_name,
        hf_avail_splits=["test", "validation"],
        evaluation_splits=["test"],
        few_shots_split="validation",
        few_shots_select="sequential",
        generation_size=32,
        metrics=[include_generative_metric],
        stop_sequence=["\n"],
        version=1,  # 1: the few-shot examples answer with the letter, not the option text
        **_regional_filter_kwargs(regional_feature),
    )


# For each language we register the full task (``regional_feature=None`` -> "all") plus the three
# cultural-sensitivity splits, for both the log-likelihood (mcf/cf/hybrid) and generative protocols.
TASKS_TABLE = [
    _make_task(language_name, code, language, formulation, regional_feature)
    for language_name, (code, language) in LANGUAGES.items()
    for formulation in FORMULATIONS
    for regional_feature in (None, *REGIONAL_FEATURES)
] + [
    _make_generative_task(language_name, code, regional_feature)
    for language_name, (code, _) in LANGUAGES.items()
    for regional_feature in (None, *REGIONAL_FEATURES)
]
