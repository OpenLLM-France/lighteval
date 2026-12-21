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

"""Tests of the scoring of the generative INCLUDE task (community_tasks/include.py, ``include_<code>_gen``)."""

from pathlib import Path

import pytest

from lighteval.models.model_output import ModelResponse
from lighteval.tasks.registry import Registry
from lighteval.tasks.requests import Doc


INCLUDE_PATH = Path(__file__).parents[3] / "community_tasks" / "include.py"
CHOICES = ["Mercure", "Mars", "Jupiter", "Vénus"]


@pytest.fixture(scope="module")
def include():
    return Registry.create_custom_tasks_module(custom_tasks=str(INCLUDE_PATH))


@pytest.mark.parametrize(
    "answer, expected",
    [
        # The letter first, possibly followed by an explanation whose words must not be read as letters.
        ("B", 1),
        ("B. Mars", 1),
        ("**B**", 1),
        ("(B)", 1),
        ("c)", 2),
        ("B\n\n**Explication :** Mars est une planète tellurique, c'est-à-dire rocheuse, d'une taille...", 1),
        # An explicit conclusion.
        ("Pour répondre, il faut comparer les planètes. La bonne réponse est D.", 3),
        ("The correct answer is **C. Jupiter**.", 2),
        ("Answer: A.", 0),
        ("Réponse : D'après les données, c'est Mars.", 1),
        ("La planète la plus chaude est **D**.", 3),
        # A reasoning left in the answer: its conclusion is read, not the letters it discusses.
        ("D'accord, je compare. Si la réponse est D, alors... Réponse finale : **B. Mars**", 1),
        ("Hmm, the user asks about planets. Mercure is close, Vénus is hot. The answer should be D. Vénus.", 3),
        ("Je compare les options A et C.\n\nEt voici la réponse en format demandé :\n\n**C.**", 2),
        ('We need to answer: "A quel endroit..." Options: A. Mercure, B. Mars', None),
        ("La réponse correcte est B. Réponse A : fausse.", 1),
        ("Hmm, l'utilisateur demande la planète. Mars est rouge. La réponse est donc B.", 1),
        ("Hmm, the user asks about planets. Mars is red. I'll answer with the letter B.", 1),
        ('We need to answer: "Quelle planète ?" Options: A. Mercure, B. Ma', None),
        # The conclusion is read, not the last line of an enumeration cut by the token budget.
        ("Plusieurs facteurs comptent, donc la réponse correcte est :\n\nA. Mercure.\nB. Mars.\nC.", 0),
        # The option text, when the answer quotes only one option.
        ("Mars", 1),
        ("Il s'agit de Vénus, à cause de son effet de serre.", 3),
        # Unreadable answers.
        ("A priori, Mercure ou Vénus.", None),
        ("A et C sont vraies, mais une seule réponse est attendue.", None),
        ("Pour résoudre ce problème, nous devons comparer", None),
        # A reasoning left in the answer is skipped.
        ("<think>Mercure est proche du Soleil, mais l'option D</think>B", 1),
        ("<|inner_prefix|>Deliberation: A or C?<|inner_suffix|>C", 2),
        ("[THINK]Hmm, A?[/THINK]**D**", 3),
    ],
)
def test_extract_include_answer(include, answer, expected):
    assert include.extract_include_answer(answer, CHOICES) == expected


def test_generative_match_uses_the_post_processed_answer(include):
    doc = Doc(query="Quelle planète ?", choices=list("ABCD"), gold_index=1, specific={"options": CHOICES})
    scorer = include.IncludeGenerativeMatch()
    # Reading the last letter of this answer gave "c" (from "c'est-à-dire") instead of B.
    response = ModelResponse(text=["B\n\nExplication : Mars, c'est-à-dire la planète rouge."])
    assert scorer.compute(model_response=response, doc=doc) == 1.0
    response = ModelResponse(text=["<think>...</think>\n\nA"], text_post_processed=["A"])
    assert scorer.compute(model_response=response, doc=doc) == 0.0


def test_generative_fewshot_answer_is_the_letter(include):
    line = {
        "question": "Quelle planète est rouge ?",
        "option_a": "Mercure",
        "option_b": "Mars",
        "option_c": "Jupiter",
        "option_d": "Vénus",
        "answer": 1,
    }
    doc = include._generative_prompt_fn(line, "include_fr_gen")
    assert doc.query.endswith("Answer with the letter of the correct option (A, B, C, or D).")
    # Few-shot examples are answered with `get_golds()[0]`: it must be the letter, as the instruction asks.
    assert doc.get_golds() == ["B"]
    assert doc.specific["options"] == ["Mercure", "Mars", "Jupiter", "Vénus"]
