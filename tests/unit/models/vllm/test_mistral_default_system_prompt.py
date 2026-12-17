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

"""Mistral (tekken) tokenizer handling: default system prompt of the HF chat template, which
mistral_common does not apply, and chat prompts kept as native token ids."""

from lighteval.models.vllm.vllm_model import _mistral_default_system_prompt, _MistralTokenIdsChatTokenizer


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


class _FakeMistralTokenizer:
    """Like vLLM's MistralTokenizer in recent versions: ``tokenize=False`` returns a string."""

    eos_token = "</s>"

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, **kwargs):
        if not tokenize:
            return "<s>" + "".join(f"[INST]{m['content']}[/INST]" for m in messages)
        return [1] + [i for m in messages for i in (3, 100 + len(m["content"]), 4)]

    def __call__(self, inputs, add_special_tokens=False):
        return {"input_ids": [list(x) for x in inputs]}


def test_mistral_chat_template_returns_native_ids():
    tok = _MistralTokenIdsChatTokenizer(_FakeMistralTokenizer())
    ids = tok.apply_chat_template([{"role": "user", "content": "Q"}], tokenize=False, add_generation_prompt=True)
    assert ids == [1, 3, 101, 4]
    # The encoding step passes the ids through unchanged.
    assert tok([ids], add_special_tokens=False)["input_ids"] == [[1, 3, 101, 4]]


def test_mistral_chat_template_unwraps_batch_encoding():
    class _BatchEncodingTokenizer(_FakeMistralTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            return {"input_ids": super().apply_chat_template(messages, **kwargs)}

    tok = _MistralTokenIdsChatTokenizer(_BatchEncodingTokenizer())
    assert tok.apply_chat_template([{"role": "user", "content": "Q"}], tokenize=False) == [1, 3, 101, 4]


def test_mistral_wrapper_forwards_attributes():
    inner = _FakeMistralTokenizer()
    tok = _MistralTokenIdsChatTokenizer(inner)
    tok.pad_token = tok.eos_token
    assert inner.pad_token == "</s>"


def test_loglikelihood_pairs_accept_a_token_id_context():
    from types import SimpleNamespace

    from lighteval.models.abstract_model import LightevalModel

    model = SimpleNamespace(tok_encode=lambda text, add_special_tokens=None: [ord(c) for c in text])
    contexts, continuations = LightevalModel.tok_encode_pair(model, [1, 3, 101, 4], [" A", " B"])
    assert contexts == [[1, 3, 101, 4], [1, 3, 101, 4]]
    assert continuations == [[32, 65], [32, 66]]


def test_default_system_prompt_can_be_disabled():
    from lighteval.models.vllm.vllm_model import VLLMModelConfig

    assert VLLMModelConfig(model_name="m").mistral_default_system_prompt is True
    config = VLLMModelConfig.from_args("model_name=m,mistral_default_system_prompt=False")
    assert config.mistral_default_system_prompt is False
