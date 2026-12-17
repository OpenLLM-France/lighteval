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

import json
import logging
import math
import os
from dataclasses import replace
from types import SimpleNamespace

import pytest

from community_tasks import luciole_rag_v2 as luciole_rag
from lighteval.utils.utils import as_list


M = luciole_rag.JUDGE_METRIC_NAMES


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ('{"refused": true, "justification": "missing evidence"}', True),
        ('```json\n{"refused": false, "justification": "answered"}\n```', False),
        ('Result: {"refused": "yes", "justification": "missing evidence"}', True),
        ('{"refused": false, "justification": "the literal {x} is harmless"}', False),
    ],
)
def test_parse_refusal_judge_response_variants(response, expected):
    assert luciole_rag.parse_refusal_judge_response(response) is expected


@pytest.mark.parametrize(
    "response",
    [
        "The assistant refused to answer.",
        '{"unknown": true}',
        '{"refused": "maybe"}',
        None,
    ],
)
def test_parse_refusal_judge_response_rejects_ambiguous_output(response):
    assert luciole_rag.parse_refusal_judge_response(response) is None


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        # Trace closed: only the verdict after it counts, not the draft inside.
        ('<think>Draft: {"refused": false}. No, it declines.</think>\n{"refused": true}', True),
        # Trace cut by the budget: no verdict, even if the trace holds one.
        ('<think>Draft: {"refused": true} but let me check', None),
        # Start tag left in the prompt by the chat template: only the end tag is generated.
        ('Draft: {"refused": false}. No, it declines.</think>\n{"refused": true}', True),
        ('Draft: {"refused": false}. [/THINK] {"refused": true}', True),
        # A stray end tag after the verdict.
        ('{"refused": true} trailing </think>', True),
        ('```json\n{"refused": false}\n```\nNote: the response ends with </think>.', False),
        # A trace that ends without a verdict after it has none.
        ('Draft: {"refused": true} hmm.</think>', None),
    ],
)
def test_parse_refusal_judge_response_reads_past_reasoning(response, expected):
    assert luciole_rag.parse_refusal_judge_response(response) is expected


def test_judge_failures_logged_as_error_above_threshold(caplog):
    with caplog.at_level(logging.WARNING, logger=luciole_rag.__name__):
        luciole_rag._report_judge_failures("Refusal judge", [True, None, None, False])
    assert [r.levelno for r in caplog.records] == [logging.ERROR]
    assert "2/4 verdicts unreadable (50%)" in caplog.text


def test_judge_failures_below_threshold_only_warn(caplog):
    with caplog.at_level(logging.WARNING, logger=luciole_rag.__name__):
        luciole_rag._report_judge_failures("Refusal judge", [True] * 9 + [None])
        luciole_rag._report_judge_failures("Refusal judge", [True, False])
    assert [r.levelno for r in caplog.records] == [logging.WARNING]


def test_vllm_judge_shares_one_engine_and_decodes_greedily_without_thinking():
    judge = luciole_rag.LucioleRagRefusalJudge(judge_model_name="/weights/judge", judge_backend="vllm")
    options = judge.judge.backend_options
    assert options.share_engine and options.seed == 0 and options.dtype == "auto"
    # Default judge: thinking disabled, so greedy decoding.
    assert options.temperature == 0.0 and options.top_p is None
    assert options.chat_template_kwargs == {"enable_thinking": False}


@pytest.mark.skipif(
    any(
        os.getenv(v) is not None
        for v in (
            "LLM_MODEL",
            "LUCIOLE_RAG_USE_JUDGE",
            "LUCIOLE_RAG_JUDGE_BACKEND",
            "LUCIOLE_RAG_JUDGE_ENABLE_THINKING",
        )
    ),
    reason="judge settings overridden in the environment",
)
def test_default_judge_is_local_qwen3_32b_without_thinking():
    assert luciole_rag._JUDGED_RULES == {"generic"}
    assert luciole_rag._DEFAULT_JUDGE_MODEL == "Qwen/Qwen3-32B"
    assert luciole_rag._DEFAULT_JUDGE_BACKEND == "vllm"
    assert luciole_rag._THINKING_DISABLED


@pytest.mark.skipif(os.getenv("LUCIOLE_RAG_USE_JUDGE") is not None, reason="judge setting overridden")
def test_only_generic_variants_run_the_judge_by_default():
    tasks = {t.name: t for t in luciole_rag.TASKS_TABLE}

    def names(task):
        return {n for m in tasks[task].metrics for n in as_list(m.metric_name)}

    judge_names = set(luciole_rag.luciole_rag_factual_judge.metric_name)
    assert judge_names <= names("luciole_rag_v2:tatqa_generic")
    assert not judge_names & names("luciole_rag_v2:tatqa")


def test_parse_failure_logs_raw_response(caplog):
    luciole_rag._judge_parse_failure_counts.clear()
    with caplog.at_level(logging.WARNING, logger=luciole_rag.__name__):
        assert luciole_rag.parse_refusal_judge_response("not JSON") is None
    assert "Raw response #1: 'not JSON'" in caplog.text


def test_factual_parser_reads_past_a_lone_reasoning_end_tag():
    response = 'Draft: {"score": 2, "refused": true} hmm no.</think>\n{"score": 5, "refused": false}'
    assert luciole_rag.parse_factual_judge_response(response) == {"score": 5, "refused": False}


@pytest.mark.parametrize("tag", ["</think>", "[/THINK]", "<think>", "[THINK]", "<think>draft</think>"])
@pytest.mark.parametrize(
    "wrapper",
    [
        "{}",
        "```json\n{}\n```",
        "Result: {}",
        '<think>Draft: {{"score": 5, "refused": true}}</think>\n{}',
        'Draft: {{"score": 5, "refused": true}}[/THINK]\n{}',
    ],
)
def test_judge_parsers_preserve_reasoning_tags_inside_json(tag, wrapper):
    verdict = json.dumps({"score": 1, "refused": False, "justification": f'The response quotes "{tag}".'})
    response = wrapper.format(verdict)
    assert luciole_rag.parse_factual_judge_response(response) == {"score": 1, "refused": False}
    assert luciole_rag.parse_refusal_judge_response(response) is False


def test_quoted_end_tag_does_not_close_an_unfinished_trace():
    draft = json.dumps({"score": 5, "refused": True, "justification": "Draft mentions </think>."})
    response = "<think>Considering " + draft
    assert luciole_rag.parse_factual_judge_response(response) is None
    assert luciole_rag.parse_refusal_judge_response(response) is None


@pytest.mark.parametrize("verdict", ['{"score": 5, "justification": "correct"}', '{"score": 5, "refused": null}'])
def test_factual_parser_reads_a_missing_refused_flag_as_no_refusal(verdict):
    assert luciole_rag.parse_factual_judge_response(verdict) == {"score": 5, "refused": False}


@pytest.mark.parametrize(
    ("verdict", "expected"),
    [
        ('{"score": 5, "refused": true}', {"score": 1, "refused": True}),
        ('{"score": 4.0, "refused": false}', {"score": 4, "refused": False}),
        ('{"score": "3", "refused": false}', {"score": 3, "refused": False}),
        ('{"score": true, "refused": false}', None),
        ('{"score": 4.9, "refused": false}', None),
        ('{"score": "4/5", "refused": false}', None),
    ],
)
def test_factual_parser_scores(verdict, expected):
    assert luciole_rag.parse_factual_judge_response(verdict) == expected


def test_refusal_judge_counts_empty_outputs_and_reports_coverage():
    judge = luciole_rag.LucioleRagRefusalJudge(judge_model_name="judge", judge_backend="litellm")
    asked = []

    def batch(questions, answers, **kwargs):
        asked.extend(answers)
        return [{"I decline.": True, "garbled": None}[a] for a in answers], [], []

    judge.judge = SimpleNamespace(evaluate_answer_batch=batch)
    docs = [SimpleNamespace(query="q", specific={"is_unanswerable": u}) for u in (True, True, True, False)]
    texts = ["I decline.", "<think>cut by the budget", "garbled", "Paris."]
    responses = [SimpleNamespace(final_text=[t]) for t in texts]
    results = judge.compute(responses, docs)
    assert asked == ["I decline.", "garbled"]
    assert [r[M["refusal_judge_recall"]] for r in results] == [1.0, 0.0, None, None]
    assert [r[M["refusal_judge_coverage"]] for r in results] == [1.0, 1.0, 0.0, None]


def test_factual_judge_thresholds_are_named_by_their_bound():
    names = luciole_rag.luciole_rag_factual_judge.metric_name
    assert M["factual_judge_accuracy_ge_4"] in names and not any("gt_" in n for n in names)


def test_factual_parser_drops_a_verdict_with_neither_score_nor_flag():
    assert luciole_rag.parse_factual_judge_response('{"justification": "?"}') is None


@pytest.mark.parametrize(
    ("backend", "thinking", "expected"),
    [
        ("litellm", "", (512, 256)),
        ("vllm", "", (6000, 6000)),
        ("vllm", "0", (512, 256)),
        ("transformers", "0", (6000, 6000)),
    ],
)
def test_local_judges_get_room_to_reason(monkeypatch, backend, thinking, expected):
    monkeypatch.setattr(luciole_rag, "_JUDGE_MAX_TOKENS", None)
    monkeypatch.setattr(luciole_rag, "_THINKING_DISABLED", thinking == "0")
    budgets = (luciole_rag._judge_max_tokens(backend, 512), luciole_rag._judge_max_tokens(backend, 256))
    assert budgets == expected
    monkeypatch.setattr(luciole_rag, "_JUDGE_MAX_TOKENS", 9000)
    assert luciole_rag._judge_max_tokens(backend, 512) == 9000


@pytest.mark.parametrize(("excerpt", "expected"), [(".", False), ("the", False), (" … ", False), ("89", True)])
def test_empty_excerpts_are_not_verbatim(excerpt, expected):
    assert luciole_rag.excerpt_is_verbatim(excerpt, "In 2019 the margin was 89. The rest … followed.") is expected


@pytest.mark.parametrize(
    ("excerpt", "expected"), [("Alpha … The Beta", True), ("The Beta … Alpha", False), ("Alpha … Alpha", False)]
)
def test_elided_pieces_must_keep_their_order(excerpt, expected):
    assert luciole_rag.excerpt_is_verbatim(excerpt, "Alpha appeared before The Beta.") is expected


def test_curly_double_quotes_count_as_verbatim():
    assert luciole_rag.excerpt_is_verbatim('the so-called "core" business', "It is the so-called “core” business.")


def test_factual_parser_keeps_false_refusal_populated():
    assert luciole_rag.parse_factual_judge_response(
        '{"score": 4, "refused": false, "justification": "mostly correct"}'
    ) == {"score": 4, "refused": False}


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ('{"score": 0, "refused": true, "justification": "refused"}', {"score": 1, "refused": True}),
        ('{"score": null, "refused": true}', {"score": 1, "refused": True}),
        ('{"refused": true}', {"score": 1, "refused": True}),
        ('{"score": 0, "refused": false}', None),
        ('{"score": 6, "refused": false}', None),
    ],
)
def test_factual_parser_keeps_refusals_scored_off_scale(response, expected):
    assert luciole_rag.parse_factual_judge_response(response) == expected


def test_false_refusal_and_refusal_recall_keep_false_as_zero():
    class FakeFactualJudge:
        def evaluate_answer_batch(self, **kwargs):
            return [{"score": 4, "refused": False}], [], []

    class FakeRefusalJudge:
        def evaluate_answer_batch(self, **kwargs):
            return [False], [], []

    response = SimpleNamespace(final_text=["A substantive answer"])
    answerable_doc = SimpleNamespace(
        query="Answerable?",
        specific={
            "is_unanswerable": False,
            "reference_answer": "answer",
            "supporting_facts_titles": ["source"],
            "context": "[source] evidence",
        },
    )
    unanswerable_doc = SimpleNamespace(query="Unanswerable?", specific={"is_unanswerable": True})

    factual_metric = object.__new__(luciole_rag.LucioleRagFactualJudge)
    factual_metric.judge = FakeFactualJudge()
    refusal_metric = object.__new__(luciole_rag.LucioleRagRefusalJudge)
    refusal_metric.judge = FakeRefusalJudge()

    factual = factual_metric.compute([response], [answerable_doc])[0]
    refusal = refusal_metric.compute([response], [unanswerable_doc])[0]

    assert factual[M["factual_judge_accuracy_ge_5"]] == 0.0
    assert factual[M["false_refusal_judge"]] == 0.0
    assert refusal[M["refusal_judge_recall"]] == 0.0
    assert luciole_rag._nanmean_skip_none_with_stderr("metric")([None, 0.0])["metric"] == 0.0


@pytest.mark.parametrize(
    ("response", "gold", "expected"),
    [
        ("The provided documents do not allow me to answer this question.", "no", 0.0),
        ("Revenue rose from 80 million to 85 million.", "5", 0.0),
        ("No, they were not.", "no", 1.0),
        ("Net sales were <quote>157,133</quote>.", "157,133", 1.0),
        ("Le chiffre d'affaires est de 1.234.567 euros.", "1234567", 1.0),
        ("Revenue was 1.234 million.", "1234567", 0.0),
        # Words in angle brackets are not markup for a text gold.
        ("The answer is <Paris>.", "Paris", 1.0),
        ("We know a<b and c>d.", "b and c", 1.0),
        # A tag's own attribute number is not an answer.
        ('Revenue <ref id="1">rose</ref>.', "1", 0.0),
        ('Paid when amounts fall due<ref id="1">quote</ref>.', "when amounts fall due", 1.0),
        ("Accrued revenue was $5,824,000.", "5,824", 0.0),
        ("The grant was 5 million dollars.", "5,000,000", 1.0),
        ("The adjustment was $500,000.", "$0.5 million", 1.0),
        ("The ratio was 12.3.", "1.23", 0.0),
        ("The adjustment was $5.8 million.", "5,824", 0.0),
        ("Nonvested awards were $0.", "67.6", 0.0),
        ("The change was 0%.", "0", 1.0),
    ],
)
def test_answer_em_matches_whole_words_only(response, gold, expected):
    assert luciole_rag.compute_answer_em(response, gold) == expected


@pytest.mark.parametrize(
    ("response", "gold", "language", "expected"),
    [
        ("There were 5000 people.", "5", "en", 0.0),
        ("The amount was 5 dollars.", "5 million", "en", 0.0),
        ("The amount was $5,824,000.", "5.824 million", "en", 1.0),
        ("The amount was $5,824,000.", "5,824 thousand", "en", 1.0),
        ("The change was +5%.", "-5", "en", 1.0),
        ("The change was -5%.", "5", "en", 1.0),
        ("The change was −5%.", "-5", "en", 1.0),
        ("The loss was -$5 million.", "-5000000", "en", 1.0),
        ("The loss was $-5 million.", "-5000000", "en", 1.0),
        ("The loss was ($5 million).", "-5000000", "en", 1.0),
        ("The amount was $5 million.", "(5000000)", "en", 1.0),
        ("The value is 5.2.", "2", "en", 0.0),
        ("La valeur est 1,23.", "23", "fr", 0.0),
        ("La valeur est 1,23.", "1.23", "fr", 1.0),
        ("La valeur est 1,234.", "1.234", "fr", 1.0),
        ("The value is 1,234.", "1234", "en", 1.0),
        ("Le montant est 1 234,56 €.", "1234.56", "fr", 1.0),
        ("Le montant est 1\u00a0234,56 €.", "1234.56", "fr", 1.0),
        ("Le montant est 1\u202f234,56 €.", "1234.56", "fr", 1.0),
        ("Le montant est 1.234,56 €.", "1234.56", "fr", 1.0),
        ("The amount is $1,234.56.", "1234.56", "en", 1.0),
        ("Le montant est 0,5 million €.", "500000", "fr", 1.0),
        ("Le montant est 2 milliards €.", "2000000000", "fr", 1.0),
        ("La variation est -1,23 %.", "1,23", "fr", 1.0),
        ("La variation est -1,23 %.", "-1,23", "fr", 1.0),
        ("The amount is 0.", "0.000000001", "en", 0.0),
        ("The Minimum Pension Liability balance in 2018 was $10.1 million.", "(10.1)", "en", 1.0),
        ("Accumulated depreciation for 2019 is $2,378.2 million.", "2,378.2", "en", 1.0),
        ("Other financial income decreased by €23 million.", "-23", "en", 1.0),
        ("Net cash used was $415,772 thousand.", "(415,772)", "en", 1.0),
        ("The amount was 5 million.", "5 billion", "en", 0.0),
        # A space groups thousands only after a 1-3 digit head.
        ("In 2019 245 stores opened.", "245", "en", 1.0),
        ("In 2019 245 stores opened.", "2019245", "en", 0.0),
        ("En 2019, 1 234 567 € ont été versés.", "1234567", "fr", 1.0),
        # Both ends of a range are numbers, but a hyphen after a letter is still a sign.
        ("Revenue for fiscal 2018-2019 rose.", "2019", "en", 1.0),
        ("Revenue for fiscal 2018-2019 rose.", "2018", "en", 1.0),
        ("It takes 5-10 years.", "10", "en", 1.0),
        ("It takes 5–10 years.", "10", "en", 1.0),
        ("Model x-5 was sold.", "5", "en", 0.0),
    ],
)
def test_answer_em_numeric_values(response, gold, language, expected):
    assert luciole_rag.compute_answer_em(response, gold, language=language) == expected


def test_sample_metrics_use_document_language_for_numbers():
    doc = SimpleNamespace(specific={"reference_answer": "1.234", "language": "fr"})
    response = SimpleNamespace(final_text=["La valeur est 1,234."])
    assert luciole_rag.LucioleRagSampleMetrics().compute(response, doc)["answer_em"] == 1.0


def test_citation_f1_is_zero_when_expected_sources_are_not_cited():
    assert luciole_rag.evaluate_citations([], [1]) == (None, 0.0, 0.0)
    assert luciole_rag.evaluate_citations([], []) == (None, None, None)


def test_extract_citations_reads_numbers_and_excerpts():
    response = "A <ref id=\"2\">first</ref> B <ref id='5'>second</REF> C <ref id=7>never closed"
    assert luciole_rag.extract_citations(response) == [(2, "first"), (5, "second"), (7, None)]


@pytest.mark.parametrize(
    ("excerpt", "expected"),
    [
        ("Cyanide Studio est un studio  français", True),
        ("« cyanide studio est un studio français »", True),
        ("fondé en 2000 ... basé à Nanterre", True),
        ("Cyanide Studio a été fondé en 2000", False),
        ("", False),
        (None, False),
    ],
)
def test_excerpt_is_verbatim(excerpt, expected):
    chunk = "Cyanide Studio est un studio français de développement fondé en 2000 et basé à Nanterre."
    assert luciole_rag.excerpt_is_verbatim(excerpt, chunk) == expected


def test_context_numbers_chunks_in_presentation_order(monkeypatch):
    monkeypatch.setattr(luciole_rag, "SHUFFLE_CHUNKS", False)
    rows = _rag_rows(("q1", ["Byron", "Ada Lovelace"], ["b", "Ada was born in London."], [1], "London"))
    doc = luciole_rag.luciole_rag_prompt(_row(rows, 0))
    assert doc.specific["context"] == (
        "<documents>\n"
        '<document id="1" filename="Byron">\nb\n</document>\n'
        '<document id="2" filename="Ada Lovelace">\nAda was born in London.\n</document>\n'
        "</documents>"
    )
    assert doc.instruction.endswith("Here are the retrieved documents:\n\n" + doc.specific["context"])
    assert doc.specific["supporting_chunk_ids"] == [2]


def test_filename_is_escaped_like_the_training_data():
    context = luciole_rag.build_context(['AT&T "Inc" l\'entreprise'], ["a & b"])
    assert '<document id="1" filename="AT&amp;T &quot;Inc&quot; l\'entreprise">\na & b\n</document>' in context


def test_system_prompt_is_english_with_a_language_matched_refusal_phrase():
    fr = luciole_rag.build_system_prompt("<documents>\n</documents>", "fr")
    assert fr.startswith("You are an AI conversational assistant")
    assert f'respond exactly with: "{luciole_rag.REFUSAL_PHRASE["fr"]}"' in fr
    generic = luciole_rag.build_system_prompt("<documents>\n</documents>", "fr", "generic")
    assert "invite the user to rephrase the query or add relevant documents." in generic
    assert "respond exactly" not in generic


def test_strict_citations_require_a_verbatim_excerpt():
    doc = SimpleNamespace(
        specific={
            "reference_answer": "London",
            "chunk_documents": ["b", "Ada was born in London."],
            "supporting_chunk_ids": [2],
        }
    )
    metrics = luciole_rag.LucioleRagSampleMetrics()
    exact = metrics.compute(SimpleNamespace(final_text=['London <ref id="2">born in London</ref>']), doc)
    assert exact["citation_f1_strict"] == exact["citation_f1_fuzzy"] == 1.0
    paraphrase = metrics.compute(SimpleNamespace(final_text=['London <ref id="2">Ada is from London</ref>']), doc)
    assert paraphrase["citation_f1_fuzzy"] == 1.0
    assert paraphrase["citation_precision_strict"] == paraphrase["citation_recall_strict"] == 0.0


def test_answer_em_stays_fast_on_degenerate_markup_loops():
    import time

    # The loop must not follow a number: the number's match would take the
    # whole whitespace run, with no backtracking. Without whitespace
    # collapsing, these 80 "<br>" take over 10 s; with it, under 1 ms.
    response = "Americas:" + " <br>" * 80 + " A decrease of $4,001,000"
    start = time.perf_counter()
    assert luciole_rag.compute_answer_em(response, "4,001,000") == 1.0
    assert time.perf_counter() - start < 1.0


def _rag_rows(*rows):
    """Columns of rows given as ``(id, titles, documents, supporting_index, answer)``."""
    keys = ("id", "titles", "retrieved_documents", "supporting_index", "answer")
    return {key: [row[k] for row in rows] for k, key in enumerate(keys)}


def _row(columns, i):
    return {key: values[i] for key, values in columns.items()} | {
        "query": "Where was Ada Lovelace born?",
        "synthetic_unanswerable": False,
    }


def test_rows_without_support_are_unanswerable(monkeypatch):
    monkeypatch.setattr(luciole_rag, "SHUFFLE_CHUNKS", False)
    rows = _rag_rows(("q1", ["Byron", "Babbage"], ["b", "c"], [], ""))
    doc = luciole_rag.luciole_rag_prompt(_row(rows, 0) | {"synthetic_unanswerable": True})
    assert doc.specific["is_unanswerable"] and doc.specific["drop_supports"]
    assert doc.choices == [""] and doc.specific["supporting_chunk_ids"] == []
    assert doc.specific["chunk_titles"] == ["Byron", "Babbage"]


def test_source_rows_are_refused():
    row = _row(_rag_rows(("q1", ["Byron"], ["b"], [0], "b")), 0)
    del row["synthetic_unanswerable"]
    with pytest.raises(ValueError, match="build_luciole_rag_eval"):
        luciole_rag.luciole_rag_prompt(row)


@pytest.mark.parametrize(
    ("cited", "required", "expected"),
    [
        ([2], [2], (1.0, 1.0, 1.0)),  # the generating chunk alone is enough
        ([4], [2], (1.0, 1.0, 1.0)),  # an alternative stands in for it
        ([2], None, (1.0, 0.25, 0.4)),  # without required, every chunk counts
        ([2, 9], [2, 7], (0.5, 0.5, 0.5)),  # two required, one cited
    ],
)
def test_citation_recall_over_a_sufficient_set(cited, required, expected):
    assert luciole_rag.evaluate_citations(cited, [2, 4, 6, 7], required=required) == pytest.approx(expected)


def test_required_index_flows_to_the_doc(monkeypatch):
    monkeypatch.setattr(luciole_rag, "SHUFFLE_CHUNKS", False)
    row = {
        "id": "q",
        "query": "q?",
        "titles": ["a", "b", "c"],
        "retrieved_documents": ["x", "y", "z"],
        "synthetic_unanswerable": False,
    }
    doc = luciole_rag.luciole_rag_prompt(row | {"supporting_index": [0, 2], "required_index": [2], "answer": "z"})
    assert (doc.specific["supporting_chunk_ids"], doc.specific["required_chunk_ids"]) == ([1, 3], [3])
    doc = luciole_rag.luciole_rag_prompt(row | {"supporting_index": [0, 2], "answer": "z"})
    assert doc.specific["required_chunk_ids"] == [1, 3]


def test_every_subset_has_a_source():
    assert set(luciole_rag.DATASET_SUBSETS) == set(luciole_rag.DATASET_SOURCES)
    tasks = {t.name: t for t in luciole_rag.TASKS_TABLE}
    openrag = tasks["luciole_rag_v2:openrag_bench"]
    assert (openrag.hf_repo, openrag.hf_subset) == ("OpenLLM-France/Luciole_RAG_bench", "openrag_bench")
    assert openrag.hf_revision
    assert all(revision for _, _, revision in luciole_rag.DATASET_SOURCES.values())


def test_generic_variants_have_no_refusal_format_metrics():
    tasks = {t.name: t for t in luciole_rag.TASKS_TABLE}
    # metric_name is a list for grouped metrics but a plain string for single ones,
    # such as the truncation/loop metrics lighteval adds to every generative task.
    strict_names = [n for m in tasks["luciole_rag_v2:tatqa"].metrics for n in as_list(m.metric_name)]
    generic_names = [n for m in tasks["luciole_rag_v2:tatqa_generic"].metrics for n in as_list(m.metric_name)]
    assert "refusal_format_compliance" in strict_names
    assert not set(luciole_rag._REFUSAL_FORMAT_METRIC_NAMES) & set(generic_names)
    doc = SimpleNamespace(specific={"is_unanswerable": True})
    response = SimpleNamespace(final_text=[luciole_rag.REFUSAL_PHRASE["en"]])
    generic_rag_metric = tasks["luciole_rag_v2:tatqa_generic"].metrics[0]
    computed = generic_rag_metric.sample_level_fn.compute(response, doc)
    assert set(computed) == set(as_list(generic_rag_metric.metric_name))


def test_v1_and_v2_coexist_in_the_registry():
    from lighteval.tasks.registry import Registry

    registry = Registry(tasks="community|luciole_rag:hotpotqa|0,community|luciole_rag_v2:hotpotqa|0")
    configs = {name: cfgs[0] for name, cfgs in registry.task_to_configs.items()}
    v1, v2 = configs["community|luciole_rag:hotpotqa"], configs["community|luciole_rag_v2:hotpotqa"]
    assert (v1.version, v2.version) == (1, 2)
    assert v2.hf_repo == "OpenLLM-France/Luciole_RAG_bench" != v1.hf_repo


def test_subset_language_beats_the_guess(monkeypatch):
    monkeypatch.setattr(luciole_rag, "SHUFFLE_CHUNKS", False)
    assert set(luciole_rag.SUBSET_LANGUAGE) == set(luciole_rag.DATASET_SUBSETS)
    row = {
        "id": "q",
        "query": "Which film starring Téa Leoni came out first?",
        "titles": ["a"],
        "retrieved_documents": ["x"],
        "supporting_index": [0],
        "answer": "x",
        "synthetic_unanswerable": False,
    }
    assert luciole_rag.detect_language(row["query"]) == "fr"
    tasks = {t.name: t for t in luciole_rag.TASKS_TABLE}
    doc = tasks["luciole_rag_v2:hotpotqa"].prompt_function(row, "luciole_rag_v2:hotpotqa")
    assert doc.specific["language"] == "en"
    assert luciole_rag.REFUSAL_PHRASE["en"] in doc.instruction


def test_tasks_declare_only_the_published_split():
    for task in luciole_rag.TASKS_TABLE:
        assert list(task.hf_avail_splits) == list(task.evaluation_splits)


def test_refusal_judge_f1_counts_the_corpus():
    # 2 correct refusals, 2 false refusals, 1 missed refusal: F1 = 4/7.
    outcomes = ["tp", "tp", "fp", "fp", "fn", "tn", None]
    result = luciole_rag._refusal_judge_f1_aggregate(outcomes)
    assert result[M["refusal_judge_f1"]] == pytest.approx(4 / 7)
    assert f"{M['refusal_judge_f1']}_stderr" in result
    assert math.isnan(luciole_rag._refusal_judge_f1_aggregate(["tn", None])[M["refusal_judge_f1"]])


def test_both_judges_feed_refusal_precision_and_f1():
    from lighteval.metrics import apply_metric

    # Answerable rows: the factual judge says refused for "Sorry"; unanswerable
    # rows: the refusal judge says refused for "Sorry", unreadable for "???".
    def factual_batch(questions, answers, **kwargs):
        return [{"score": 1 if a == "Sorry" else 5, "refused": a == "Sorry"} for a in answers], [], []

    def refusal_batch(questions, answers, **kwargs):
        return [{"Sorry": True, "???": None}.get(a, False) for a in answers], [], []

    factual = object.__new__(luciole_rag.LucioleRagFactualJudge)
    factual.judge = SimpleNamespace(evaluate_answer_batch=factual_batch)
    refusal = object.__new__(luciole_rag.LucioleRagRefusalJudge)
    refusal.judge = SimpleNamespace(evaluate_answer_batch=refusal_batch)
    metrics = [
        replace(luciole_rag.luciole_rag_factual_judge, sample_level_fn=factual),
        replace(luciole_rag.luciole_rag_refusal_judge, sample_level_fn=refusal),
    ]
    rows = [(False, "Paris"), (False, "Sorry"), (True, "Sorry"), (True, "Sorry"), (True, "Lyon"), (True, "???")]
    docs = [SimpleNamespace(query="q", specific={"is_unanswerable": u, "reference_answer": "Paris"}) for u, _ in rows]
    responses = [SimpleNamespace(final_text=[text]) for _, text in rows]
    outputs = apply_metric(responses, docs, metrics)
    assert [o.get(M["refusal_judge_f1"]) for o in outputs] == ["tn", "fp", "tp", "tp", "fn", None]
    aggregation = {}
    for metric in metrics:
        aggregation |= metric.corpus_level_fn
    precision = aggregation[M["refusal_judge_precision"]]([o.get(M["refusal_judge_precision"]) for o in outputs])
    f1 = aggregation[M["refusal_judge_f1"]]([o.get(M["refusal_judge_f1"]) for o in outputs])
    assert precision[M["refusal_judge_precision"]] == pytest.approx(2 / 3)
    assert f1[M["refusal_judge_f1"]] == pytest.approx(4 / 6)  # 2 TP, 1 FP, 1 FN


@pytest.mark.parametrize(
    ("model", "thinking", "expected"),
    [
        ("Qwen/Qwen3-32B", "0", "qwen3_32b"),
        ("Qwen/Qwen3-32B", "1", "qwen3_32b_think"),
        ("Qwen/Qwen3-32B", "", "qwen3_32b"),
        ("openai/Mistral-Small-3.1-24B-Instruct-2503", "0", "mistral_small_3_1_24b_instruct_2503"),
        ("/weights/judge/", "0", "judge"),
    ],
)
def test_judge_id_names_the_model_and_thinking(model, thinking, expected):
    assert luciole_rag._judge_id(model, thinking) == expected


def test_every_judge_metric_carries_the_judge_name():
    names = [
        *luciole_rag.luciole_rag_factual_judge.metric_name,
        *luciole_rag.luciole_rag_refusal_judge.metric_name,
    ]
    assert len(names) == len(M) and all(n.endswith(f"_{luciole_rag.JUDGE_ID}") for n in names)


@pytest.mark.parametrize(
    ("final_text", "expected"),
    [
        (["Paris."], "Paris."),
        (["<think>cut by the budget"], ""),
        ([], ""),
    ],
)
def test_final_answer_drops_an_unclosed_trace(final_text, expected):
    assert luciole_rag.final_answer(SimpleNamespace(final_text=final_text)) == expected


def test_another_build_runs_under_dev_task_names(monkeypatch):
    monkeypatch.setattr(luciole_rag, "HF_REPO", "/builds/luciole_rag_eval")
    task = luciole_rag._make_task("tatqa", "generic")
    assert task.name == "luciole_rag_v2_dev:tatqa_generic"
    assert (task.hf_repo, task.hf_revision) == ("/builds/luciole_rag_eval", None)
    monkeypatch.setattr(luciole_rag, "HF_REPO", None)
    assert luciole_rag._make_task("tatqa").name == "luciole_rag_v2:tatqa"
