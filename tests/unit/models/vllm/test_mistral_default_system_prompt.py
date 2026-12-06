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

"""Default system prompt of Mistral (tekken) chat templates, which mistral_common does not apply."""

from lighteval.models.vllm.vllm_model import _mistral_default_system_prompt


# Same structure as the Ministral-3 templates: a default system message, emitted only when the
# conversation does not start with a system message.
TEMPLATE = """{%- set default_system_message = 'Think in [THINK]...[/THINK].\\n\\nThen answer.' %}
{{- bos_token }}
{%- if messages[0]['role'] != 'system' and default_system_message != '' %}
    {{- '[SYSTEM_PROMPT]' + default_system_message + '[/SYSTEM_PROMPT]' }}
{%- endif %}
{%- for message in messages %}
    {%- if message['role'] == 'system' %}
        {{- '[SYSTEM_PROMPT]' + message['content'] + '[/SYSTEM_PROMPT]' }}
    {%- elif message['role'] == 'user' %}
        {{- '[INST]' + message['content'] + '[/INST]' }}
    {%- else %}
        {{- raise_exception('Unsupported role') }}
    {%- endif %}
{%- endfor %}
"""


def test_default_system_prompt_from_chat_template(tmp_path):
    (tmp_path / "chat_template.jinja").write_text(TEMPLATE)
    assert _mistral_default_system_prompt(str(tmp_path)) == "Think in [THINK]...[/THINK].\n\nThen answer."


def test_no_default_system_prompt(tmp_path):
    (tmp_path / "chat_template.jinja").write_text(
        TEMPLATE.replace("Think in [THINK]...[/THINK].\\n\\nThen answer.", "")
    )
    assert _mistral_default_system_prompt(str(tmp_path)) is None


def test_no_chat_template_file(tmp_path):
    assert _mistral_default_system_prompt(str(tmp_path)) is None


def test_unrenderable_template_is_not_fatal(tmp_path):
    (tmp_path / "chat_template.jinja").write_text("{{ undefined_function() }}")
    assert _mistral_default_system_prompt(str(tmp_path)) is None
