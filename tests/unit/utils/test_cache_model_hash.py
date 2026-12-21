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

import hashlib
import json

from lighteval.models.vllm.vllm_model import VLLMModelConfig
from lighteval.utils.cache_management import SampleCache


def _hash_without(config, key):
    config_dict = config.model_dump()
    config_dict.pop(key)
    return hashlib.sha256(json.dumps(config_dict, sort_keys=True, default=str).encode()).hexdigest()[:16]


def test_option_added_later_keeps_existing_hashes():
    cache = SampleCache.__new__(SampleCache)
    config = VLLMModelConfig(model_name="m")
    # At its default, the option does not change the hash computed before it existed.
    assert cache.get_model_hash(config) == _hash_without(config, "mistral_default_system_prompt")
    changed = VLLMModelConfig(model_name="m", mistral_default_system_prompt=False)
    assert cache.get_model_hash(changed) != cache.get_model_hash(config)


def test_absolute_model_path_stays_inside_cache_dir(tmp_path):
    cache_root = tmp_path / "cache"
    model_dir = tmp_path / "checkpoints" / "my-model"
    cache = SampleCache(VLLMModelConfig(model_name=str(model_dir), cache_dir=str(cache_root)))
    # The cache goes under the cache folder, not inside the checkpoint folder.
    assert cache.cache_dir.is_relative_to(cache_root)
    assert not model_dir.exists()


def test_relative_model_name_keeps_cache_layout():
    assert SampleCache._model_cache_subdir("org/model") == SampleCache._model_cache_subdir("org/model")
    assert str(SampleCache._model_cache_subdir("org/model")) == "org/model"
    assert ".." not in SampleCache._model_cache_subdir("../../etc/model").parts
