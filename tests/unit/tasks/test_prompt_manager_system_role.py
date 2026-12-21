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

"""Chat templates that refuse the system role (e.g. gemma-2) get the system text in the user turn."""

import pytest
from jinja2.exceptions import TemplateError

from lighteval.tasks.prompt_manager import PromptManager, merge_system_into_user
from lighteval.tasks.requests import Doc


class FakeTokenizer:
    """Renders messages as `role: content` lines, refusing the system role when asked to."""

    def __init__(self, refuse_system, message="System role not supported"):
        self.refuse_system, self.message = refuse_system, message

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        if self.refuse_system and messages[0]["role"] == "system":
            raise TemplateError(self.message)
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"


def _prompt(tokenizer):
    pm = PromptManager(use_chat_template=True, tokenizer=tokenizer, system_prompt="Be brief.")
    return pm.prepare_prompt(Doc(query="Hello?", choices=[""], gold_index=0))


def test_system_role_kept_when_supported():
    assert _prompt(FakeTokenizer(refuse_system=False)).startswith("system: Be brief.\nuser: ")


def test_system_role_merged_when_refused():
    prompt = _prompt(FakeTokenizer(refuse_system=True))
    assert "system:" not in prompt
    assert prompt.startswith("user: Be brief.\n\n")
    assert "Hello?" in prompt


def test_other_template_errors_are_raised():
    with pytest.raises(TemplateError):
        _prompt(FakeTokenizer(refuse_system=True, message="Conversation roles must alternate"))


def test_merge_system_into_user():
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "U"},
        {"role": "assistant", "content": "A"},
    ]
    assert merge_system_into_user(messages) == [
        {"role": "user", "content": "S\n\nU"},
        {"role": "assistant", "content": "A"},
    ]
    assert merge_system_into_user(messages[1:]) is None
    assert merge_system_into_user([{"role": "system", "content": [{"type": "text"}]}, messages[1]]) is None
