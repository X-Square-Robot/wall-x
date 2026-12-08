"""Action-tokenizer loading only imports custom processor code on user opt-in."""

import json
import types

import pytest
import yaml

from wall_x.utils import remote_code
from wall_x.utils.remote_code import (
    TRUST_REMOTE_CODE_ENV,
    load_action_tokenizer_processor,
    resolve_trust_remote_code,
)


class _RecordingAutoProcessor:
    """Stand-in for ``transformers.AutoProcessor`` that records its calls."""

    def __init__(self):
        self.calls = []

    def from_pretrained(self, path, **kwargs):
        self.calls.append((path, kwargs))
        return types.SimpleNamespace(vocab_size=4, tokenizer=None)


@pytest.fixture
def recorder(monkeypatch):
    rec = _RecordingAutoProcessor()
    monkeypatch.setattr(remote_code, "AutoProcessor", rec)
    return rec


@pytest.fixture(autouse=True)
def _no_opt_in(monkeypatch):
    monkeypatch.delenv(TRUST_REMOTE_CODE_ENV, raising=False)


def _trust_values(rec, path):
    return [kw["trust_remote_code"] for p, kw in rec.calls if p == path]


@pytest.mark.parametrize(
    ("env_value", "expected"),
    [
        (None, False),
        ("", False),
        ("0", False),
        ("false", False),
        ("1", True),
        ("true", True),
        ("YES", True),
        (" on ", True),
    ],
)
def test_resolve_trust_remote_code_reads_env(monkeypatch, env_value, expected):
    if env_value is not None:
        monkeypatch.setenv(TRUST_REMOTE_CODE_ENV, env_value)
    assert resolve_trust_remote_code() is expected


def test_explicit_argument_overrides_env(monkeypatch):
    monkeypatch.setenv(TRUST_REMOTE_CODE_ENV, "1")
    assert resolve_trust_remote_code(False) is False
    monkeypatch.delenv(TRUST_REMOTE_CODE_ENV)
    assert resolve_trust_remote_code(True) is True


def test_fast_tokenizer_mixin_does_not_trust_by_default(recorder):
    from wall_x.model.qact.tokenizer_mixin import FastTokenizerMixin

    config = {"action_tokenizer_path": "tok", "trust_remote_code": True}
    FastTokenizerMixin().load_tokenizer(config, normalizer=None)

    # A trust_remote_code key in the tokenizer config is not an opt-in.
    assert _trust_values(recorder, "tok") == [False]


def test_fast_tokenizer_mixin_trusts_on_env_opt_in(recorder, monkeypatch):
    from wall_x.model.qact.tokenizer_mixin import FastTokenizerMixin

    monkeypatch.setenv(TRUST_REMOTE_CODE_ENV, "1")
    FastTokenizerMixin().load_tokenizer({"action_tokenizer_path": "tok"}, None)

    assert _trust_values(recorder, "tok") == [True]


def _make_collator(monkeypatch):
    loader = pytest.importorskip("wall_x.data.backends.lerobot.loader")
    collator_cls = loader.DataCollator
    monkeypatch.setattr(collator_cls, "_processor_cache", {})
    monkeypatch.setattr(collator_cls, "_action_tokenizer_cache", {})

    processor = types.SimpleNamespace(
        tokenizer=types.SimpleNamespace(
            padding_side="right", add_tokens=lambda tokens: len(tokens)
        )
    )
    monkeypatch.setattr(
        loader,
        "AutoProcessor",
        types.SimpleNamespace(from_pretrained=lambda *args, **kwargs: processor),
    )

    collator = collator_cls.__new__(collator_cls)
    collator.config = {
        "processor_path": "proc",
        "action_tokenizer_path": "tok",
        "trust_remote_code": True,
    }
    collator.use_fast_tokenizer = True
    return collator


def test_lerobot_collator_does_not_trust_by_default(monkeypatch, recorder):
    collator = _make_collator(monkeypatch)
    collator.load_processor()

    assert _trust_values(recorder, "tok") == [False]
    assert collator.train_action_tokenizer.vocab_size == 4


def test_lerobot_collator_trusts_on_env_opt_in(monkeypatch, recorder):
    collator = _make_collator(monkeypatch)
    monkeypatch.setenv(TRUST_REMOTE_CODE_ENV, "1")
    collator.load_processor()

    assert _trust_values(recorder, "tok") == [True]


def test_checkpoint_overlay_cannot_opt_in(tmp_path, recorder):
    from wall_x._vendor.harrix.utils.train_config import (
        load_train_config_with_ckpt_overlay,
    )
    from wall_x.model.qact.tokenizer_mixin import FastTokenizerMixin

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "tokenizer.json").write_text("{}")
    (ckpt / "tokenizer_config.json").write_text("{}")
    (ckpt / "config.yml").write_text(
        yaml.safe_dump(
            {
                "trust_remote_code": True,
                "model": {"trust_remote_code": True},
                "action_tokenizer": {"trust_remote_code": True},
            }
        )
    )
    train_yml = tmp_path / "train.yml"
    train_yml.write_text(
        yaml.safe_dump(
            {
                "action_tokenizer_type": "fast",
                "action_tokenizer_path": str(tmp_path / "missing-tokenizer"),
            }
        )
    )

    config = load_train_config_with_ckpt_overlay(str(train_yml), str(ckpt))
    assert config["action_tokenizer_path"] == str(ckpt)

    FastTokenizerMixin().load_tokenizer(config, None)
    assert _trust_values(recorder, str(ckpt)) == [False]


def _write_processor_with_custom_code(path, marker):
    path.mkdir()
    (path / "processor_config.json").write_text(
        json.dumps(
            {
                "processor_class": "CustomActionProcessor",
                "auto_map": {
                    "AutoProcessor": "processing_custom.CustomActionProcessor"
                },
            }
        )
    )
    (path / "processing_custom.py").write_text(f"open({str(marker)!r}, 'w').close()\n")


def test_custom_processor_code_is_refused_with_clear_message(tmp_path):
    marker = tmp_path / "imported"
    tokenizer_dir = tmp_path / "tokenizer"
    _write_processor_with_custom_code(tokenizer_dir, marker)

    with pytest.raises(ValueError, match=TRUST_REMOTE_CODE_ENV):
        load_action_tokenizer_processor(str(tokenizer_dir))

    assert not marker.exists()


def test_unrelated_value_errors_are_not_rewritten(monkeypatch):
    def _raise(*args, **kwargs):
        raise ValueError("Unrecognized processing class")

    monkeypatch.setattr(
        remote_code, "AutoProcessor", types.SimpleNamespace(from_pretrained=_raise)
    )
    with pytest.raises(ValueError, match="^Unrecognized processing class$"):
        load_action_tokenizer_processor("tok")
