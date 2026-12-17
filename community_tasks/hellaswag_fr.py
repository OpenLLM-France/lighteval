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
HellaSwag-fr on EuroEval's questions, in several formulations

dataset:
jon-tow/okapi_hellaswag

abstract:
French HellaSwag (Okapi machine translation, as `lighteval|mlmm_hellaswag_fra_*`), restricted to
the questions of EuroEval's HellaSwag-fr: its 2048 test questions are evaluated, and the few-shot
examples come from its 1024 train questions. EuroEval's dataset (`EuroEval/hellaswag-fr-mini`) is a
subset of the same Okapi validation split, with the same contexts, endings and answers; the row
numbers of its splits are stored in `hellaswag_fr_euroeval_rows.json`. This makes the formulations
below comparable with each other and with EuroEval's scores, on the same questions.

languages:
french

tags:
common-sense, multiple-choice, french

paper:
https://euroeval.com/datasets/french/#hellaswag-fr

--------------------------------------------------------------------------------------------------
How to run::

    lighteval vllm "model_name=..." "community|hellaswag_fr_ee_mcf|5" --custom-tasks community_tasks/hellaswag_fr.py

Tasks (any number of few-shot examples, drawn from EuroEval's train questions and balanced over the
answers):
  * ``hellaswag_fr_ee_cf``: the endings are scored by their log-likelihood, without showing them
    (as `mlmm_hellaswag_fra_cf`);
  * ``hellaswag_fr_ee_hybrid``: the endings are shown as lettered options, and scored by their
    log-likelihood;
  * ``hellaswag_fr_ee_mcf``: the endings are shown as lettered options, and the letters are scored
    by their log-likelihood (as `mlmm_hellaswag_fra_mcf`);
  * ``hellaswag_fr_ee_gen``: the same prompt as MCF, but the model is asked to write the letter of
    its answer, which is read as for the generative INCLUDE task (`include.py`).
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
from datasets import DatasetDict

from lighteval.metrics.dynamic_metrics import LogLikelihoodAccMetric
from lighteval.metrics.metrics_sample import SampleLevelComputation
from lighteval.metrics.normalizations import LogProbCharNorm, LogProbTokenNorm
from lighteval.metrics.utils.metric_utils import SampleLevelMetric, SamplingMethod
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.multilingual.utils.task_utils import get_metrics_for_formulation
from lighteval.tasks.requests import Doc
from lighteval.tasks.templates.hellaswag import get_hellaswag_prompt_function
from lighteval.tasks.templates.utils.formulation import CFFormulation, HybridFormulation, MCFFormulation
from lighteval.utils.language import Language


HF_REPO = "jon-tow/okapi_hellaswag"
HF_REVISION = "e5e8c0e0d389f100a7e3af5c3e8f2993b0c1ed86"
ROWS_FILE = Path(__file__).with_name("hellaswag_fr_euroeval_rows.json")
LETTERS = "ABCD"
GEN_INSTRUCTION = "Answer with the letter of the correct option (A, B, C, or D)."
MCF_ANSWER_PREFIX = "Réponse:"


def _load_include_module():
    """The generative INCLUDE task module (`include.py`, next to this file), for its answer reader."""
    spec = importlib.util.spec_from_file_location("community_include_tasks", Path(__file__).with_name("include.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


extract_letter_answer = _load_include_module().extract_include_answer


def euroeval_splits(dataset: DatasetDict) -> DatasetDict:
    """EuroEval's train and test questions, in EuroEval's order, from the Okapi validation split."""
    rows = json.loads(ROWS_FILE.read_text())
    validation = dataset["validation"]
    return DatasetDict({"train": validation.select(rows["train"]), "test": validation.select(rows["test"])})


def _adapter(line: dict) -> dict:
    return {
        "ctx_a": line["ctx_a"],
        "ctx_b": line["ctx_b"],
        "continuations": line["endings"],
        "gold_idx": int(line["label"]),
    }


_MCF_PROMPT = get_hellaswag_prompt_function(Language.FRENCH, _adapter, formulation=MCFFormulation())


def generative_prompt(line: dict, task_name: str | None = None) -> Doc:
    """The MCF prompt, asking for the letter of the answer instead of ending with "Réponse:"."""
    mcf = _MCF_PROMPT(line, task_name)
    query = mcf.query.rstrip()
    if not query.endswith(MCF_ANSWER_PREFIX):
        raise ValueError(f"Unexpected MCF prompt: {query!r}")
    query = query[: -len(MCF_ANSWER_PREFIX)].rstrip() + "\n" + GEN_INSTRUCTION
    # The choices are the letters, so that the few-shot examples answer with the letter.
    return Doc(
        task_name=task_name,
        query=query,
        choices=list(LETTERS),
        gold_index=mcf.gold_index,
        specific={"options": list(line["endings"])},
    )


class LetterMatch(SampleLevelComputation):
    """1 if the option chosen by the generated answer (see `include.extract_include_answer`) is the gold one."""

    def compute(self, model_response, doc, **kwargs) -> float:
        text = ""
        for attr in ("final_text", "text"):
            seq = getattr(model_response, attr, None)
            if seq:
                text = seq[0]
                break
        gold = doc.gold_index if isinstance(doc.gold_index, int) else doc.gold_index[0]
        return 1.0 if extract_letter_answer(text, doc.specific["options"]) == gold else 0.0


letter_match_metric = SampleLevelMetric(
    metric_name="acc",
    sample_level_fn=LetterMatch(),
    category=SamplingMethod.GENERATIVE,
    corpus_level_fn=np.mean,
    higher_is_better=True,
)


def _common(name: str) -> dict:
    return {
        "name": f"hellaswag_fr_ee_{name}",
        "suite": ["community"],
        "hf_repo": HF_REPO,
        "hf_subset": "fr",
        "hf_revision": HF_REVISION,
        "hf_dataset_transform": euroeval_splits,
        "hf_avail_splits": ["train", "test"],
        "evaluation_splits": ["test"],
        "few_shots_split": "train",
        "few_shots_select": "balanced",
        "version": 0,
    }


def _loglikelihood_task(formulation) -> LightevalTaskConfig:
    return LightevalTaskConfig(
        prompt_function=get_hellaswag_prompt_function(Language.FRENCH, _adapter, formulation=formulation),
        metrics=get_metrics_for_formulation(
            formulation,
            [
                LogLikelihoodAccMetric(normalization=LogProbTokenNorm()),
                LogLikelihoodAccMetric(normalization=LogProbCharNorm()),
            ],
        ),
        **_common(formulation.name.lower()),
    )


TASKS_TABLE = [
    *(_loglikelihood_task(formulation) for formulation in (CFFormulation(), HybridFormulation(), MCFFormulation())),
    LightevalTaskConfig(
        prompt_function=generative_prompt,
        metrics=[letter_match_metric],
        generation_size=32,
        stop_sequence=["\n"],
        **_common("gen"),
    ),
]
