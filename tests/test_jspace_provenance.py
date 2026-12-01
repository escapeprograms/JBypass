"""Lens provenance sidecars and the stamp command's checks (model-free; tiny lens files and
fake adapter folders in tmp_path)."""

import json
import os
from pathlib import Path

import jlens
import pytest
import torch

from jspace.config import JSpaceConfig
from jspace.fit_lens import FIT_CORPUS, fit_recipe
from jspace.provenance import (
    ASSERTED, FIT, LensProvenance, check_resume, checkpoint_path, provenance_for, read_provenance, require_lens_of,
    sidecar_path, write_provenance,
)
from jspace.run_stamp_lens import check_stampable, stamp_lens
from model.lora import ADAPTER_WEIGHTS_FILE, PROFILE_FILE

PROFILE = "qwen3-1.7b"
RECIPE = {"corpus": FIT_CORPUS, "n_prompts": 3, "max_seq_len": 128}


def _adapter(tmp_path: Path, name: str = "mclamp", weights: bytes = b"weights", profile: str = PROFILE) -> Path:
    """A fake saved adapter folder: a small weights file and the profile file."""
    folder = tmp_path / "runs" / name
    folder.mkdir(parents=True)
    (folder / ADAPTER_WEIGHTS_FILE).write_bytes(weights)
    (folder / PROFILE_FILE).write_text(json.dumps({"profile": profile}), encoding="utf-8")
    return folder


def _lens(tmp_path: Path, name: str = "mclamp.pt", n_prompts: int = 3) -> Path:
    """A tiny lens file holding n_prompts."""
    path = tmp_path / "lenses" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    jlens.JacobianLens({0: torch.eye(4)}, n_prompts=n_prompts, d_model=4).save(str(path))
    return path


def _stamped(tmp_path: Path, adapter: Path | None) -> Path:
    lens = _lens(tmp_path)
    write_provenance(lens, provenance_for(PROFILE, adapter, RECIPE, FIT))
    return lens


def _set_mtime(path: Path, seconds: float) -> None:
    os.utime(path, (seconds, seconds))


def test_sidecar_and_checkpoint_paths_sit_beside_the_lens():
    assert sidecar_path(Path("lenses/mclamp.pt")) == Path("lenses/mclamp.pt.json")
    assert checkpoint_path("lenses/mclamp.pt") == Path("lenses/mclamp.pt.ckpt")


def test_provenance_round_trips_and_fingerprints_the_adapter_weights(tmp_path):
    adapter = _adapter(tmp_path)
    prov = provenance_for(PROFILE, adapter, RECIPE, FIT)
    assert prov.adapter == "mclamp" and len(prov.adapter_fingerprint) == 64
    lens = _lens(tmp_path)
    write_provenance(lens, prov)
    assert read_provenance(lens) == prov
    base = provenance_for(PROFILE, None, RECIPE, ASSERTED)
    assert base.adapter is None and base.adapter_fingerprint is None


def test_provenance_rejects_an_unknown_source():
    with pytest.raises(ValueError, match="source"):
        LensProvenance(PROFILE, None, None, RECIPE, "guessed")


def test_fit_recipe_records_corpus_prompts_and_length():
    assert fit_recipe(JSpaceConfig(), 3) == RECIPE


def test_require_lens_of_accepts_its_own_model(tmp_path):
    adapter = _adapter(tmp_path)
    lens = _stamped(tmp_path, adapter)
    assert require_lens_of(lens, PROFILE, adapter).recipe == RECIPE


def test_require_lens_of_accepts_a_base_lens_for_the_base_model(tmp_path):
    lens = _stamped(tmp_path, None)
    assert require_lens_of(lens, PROFILE, None).adapter is None


def test_require_lens_of_rejects_another_profile(tmp_path):
    lens = _stamped(tmp_path, None)
    with pytest.raises(ValueError, match="profile"):
        require_lens_of(lens, "qwen3-0.6b", None)


def test_require_lens_of_rejects_another_adapter_folder(tmp_path):
    lens = _stamped(tmp_path, _adapter(tmp_path))
    with pytest.raises(ValueError, match="adapter: lens has 'mclamp', expected 'mexp'"):
        require_lens_of(lens, PROFILE, _adapter(tmp_path, "mexp"))


def test_require_lens_of_rejects_an_adapter_lens_for_the_base_model(tmp_path):
    lens = _stamped(tmp_path, _adapter(tmp_path))
    with pytest.raises(ValueError, match="adapter"):
        require_lens_of(lens, PROFILE, None)


def test_require_lens_of_rejects_retrained_adapter_weights(tmp_path):
    adapter = _adapter(tmp_path)
    lens = _stamped(tmp_path, adapter)
    (adapter / ADAPTER_WEIGHTS_FILE).write_bytes(b"retrained")
    with pytest.raises(ValueError, match="adapter_fingerprint"):
        require_lens_of(lens, PROFILE, adapter)


def test_require_lens_of_without_a_sidecar_names_the_stamp_command(tmp_path):
    with pytest.raises(FileNotFoundError, match="jspace.run_stamp_lens"):
        require_lens_of(_lens(tmp_path), PROFILE, None)


def test_check_resume_passes_without_a_checkpoint(tmp_path):
    check_resume(_lens(tmp_path), provenance_for(PROFILE, None, RECIPE, FIT))


def test_check_resume_allows_more_prompts_and_rejects_another_recipe(tmp_path):
    lens = _stamped(tmp_path, None)
    checkpoint_path(lens).write_bytes(b"")
    check_resume(lens, provenance_for(PROFILE, None, {**RECIPE, "n_prompts": 10}, FIT))
    with pytest.raises(ValueError, match="max_seq_len"):
        check_resume(lens, provenance_for(PROFILE, None, {**RECIPE, "max_seq_len": 256}, FIT))


def test_check_resume_rejects_a_retrained_adapter(tmp_path):
    adapter = _adapter(tmp_path)
    lens = _stamped(tmp_path, adapter)
    checkpoint_path(lens).write_bytes(b"")
    (adapter / ADAPTER_WEIGHTS_FILE).write_bytes(b"retrained")
    with pytest.raises(ValueError, match="adapter_fingerprint"):
        check_resume(lens, provenance_for(PROFILE, adapter, RECIPE, FIT))


def test_stamp_writes_an_asserted_sidecar(tmp_path):
    adapter = _adapter(tmp_path)
    lens = _lens(tmp_path)
    _set_mtime(adapter / ADAPTER_WEIGHTS_FILE, 1_000_000)
    prov = stamp_lens(lens, PROFILE, adapter, 3, JSpaceConfig())
    assert prov.source == ASSERTED and prov.recipe == RECIPE
    assert require_lens_of(lens, PROFILE, adapter) == prov


def test_stamp_refuses_a_lens_that_already_has_a_sidecar(tmp_path):
    lens = _stamped(tmp_path, None)
    with pytest.raises(FileExistsError, match="sidecar"):
        check_stampable(lens, PROFILE, None, 3)


def test_stamp_refuses_a_missing_lens(tmp_path):
    with pytest.raises(FileNotFoundError, match="no lens file"):
        check_stampable(tmp_path / "missing.pt", PROFILE, None, 3)


def test_stamp_refuses_a_wrong_prompt_count(tmp_path):
    with pytest.raises(ValueError, match="3 prompts"):
        check_stampable(_lens(tmp_path), PROFILE, None, 100)


def test_stamp_refuses_an_adapter_newer_than_the_lens(tmp_path):
    adapter = _adapter(tmp_path)
    lens = _lens(tmp_path)
    _set_mtime(lens, 1_000_000)
    _set_mtime(adapter / ADAPTER_WEIGHTS_FILE, 2_000_000)
    with pytest.raises(ValueError, match="newer"):
        check_stampable(lens, PROFILE, adapter, 3)
    assert not sidecar_path(lens).exists()


def test_stamp_refuses_an_adapter_of_another_profile(tmp_path):
    adapter = _adapter(tmp_path, profile="qwen3-0.6b")
    with pytest.raises(ValueError, match="qwen3-0.6b"):
        check_stampable(_lens(tmp_path), PROFILE, adapter, 3)
