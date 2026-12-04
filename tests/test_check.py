"""Tests for `python -m verifier check`. The two pretrained models are replaced by fakes here, so
these tests check the logic of the check, not the real models."""

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from conftest import MINI_TEXTBOOK, ROOT
from verifier import check as check_module
from verifier.check import FAIL, OK, WARN, format_checks, run_checks
from verifier.config import Config
from verifier.nli import NLIScores


def by_name(results, prefix):
    found = [r for r in results if r.name.startswith(prefix)]
    assert found, f"no check named {prefix!r}: {[r.name for r in results]}"
    return found[0]


def test_stub_workspace_reports_the_stub_and_a_good_index(fresh_workspace, spacy_model):
    cfg, base = fresh_workspace
    results = run_checks(cfg, base)
    backend = by_name(results, "backend")
    assert backend.status == WARN and "stub" in backend.detail
    assert by_name(results, "index").status == OK
    assert by_name(results, "index matches backend").status == OK
    assert by_name(results, "spaCy").status == OK
    assert by_name(results, "textbook size").status == WARN  # the sample book is tiny
    assert by_name(results, "settings").status == WARN  # placeholders until tuned
    assert "OK" in format_checks(results)


def test_a_missing_index_is_a_failure_that_names_the_fix(tmp_path):
    cfg = Config(backend="stub", index_dir=str(tmp_path / "nowhere"), log_dir=str(tmp_path / "logs"))
    result = by_name(run_checks(cfg, tmp_path), "index")
    assert result.status == FAIL and "build-index" in result.detail


def test_an_index_from_the_wrong_encoder_is_a_failure(fresh_workspace):
    cfg, base = fresh_workspace
    manifest_path = Path(cfg.index_dir) / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["encoder"] = "sentence-transformers/all-MiniLM-L6-v2"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert by_name(run_checks(cfg, base), "index matches backend").status == FAIL


def test_a_chapter_limit_changed_after_the_build_is_a_warning(fresh_workspace):
    cfg, base = fresh_workspace
    result = by_name(run_checks(replace(cfg, only_chapters=[5]), base), "chapter limit")
    assert result.status == WARN and "rebuild" in result.detail


def test_section_exclusion_changed_after_the_build_is_a_warning(fresh_workspace):
    cfg, base = fresh_workspace
    result = by_name(run_checks(replace(cfg, exclude_sections=["Exercises"]), base), "section exclusion")
    assert result.status == WARN and "rebuild" in result.detail


def test_an_index_built_before_unicode_normalisation_is_flagged(fresh_workspace):
    cfg, base = fresh_workspace
    manifest_path = Path(cfg.index_dir) / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["segmentation"]["normalize_unicode"]  # what an index from the first version looks like
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    result = by_name(run_checks(cfg, base), "unicode normalisation")
    assert result.status == WARN and "rebuild" in result.detail


class _Encoder:
    name = "fake-encoder"

    def encode(self, texts):
        return np.zeros((len(texts), 384), dtype=np.float32)


class _GoodNLI:
    name = "fake-nli"
    _device = "cpu"

    def score(self, premises, hypothesis):
        if "does not group" in hypothesis:
            return [NLIScores(0.02, 0.96, 0.02)]
        if "B-tree" in hypothesis:
            return [NLIScores(0.03, 0.02, 0.95)]
        return [NLIScores(0.97, 0.01, 0.02)]


class _LazyNLI(_GoodNLI):
    def score(self, premises, hypothesis):
        return [NLIScores(0.1, 0.1, 0.8)]


def test_model_checks_pass_for_a_model_that_reads_the_three_pairs_correctly(fresh_workspace, monkeypatch):
    cfg, base = fresh_workspace
    monkeypatch.setattr(check_module, "make_encoder", lambda cfg: _Encoder())
    monkeypatch.setattr(check_module, "make_nli", lambda cfg: _GoodNLI())
    results = run_checks(replace(cfg, backend="real"), base)
    assert by_name(results, "backend").status == OK
    assert by_name(results, "dense model").status == OK
    assert by_name(results, "NLI model").status == OK


def test_model_checks_flag_a_model_that_misreads_the_pairs(fresh_workspace, monkeypatch):
    cfg, base = fresh_workspace
    monkeypatch.setattr(check_module, "make_encoder", lambda cfg: _Encoder())
    monkeypatch.setattr(check_module, "make_nli", lambda cfg: _LazyNLI())
    result = by_name(run_checks(replace(cfg, backend="real"), base), "NLI model")
    assert result.status == WARN and "expected entailment" in result.detail


def test_a_model_that_cannot_load_is_a_failure_that_says_why(fresh_workspace, monkeypatch):
    cfg, base = fresh_workspace

    def cannot_load(_cfg):
        raise RuntimeError("no internet")

    monkeypatch.setattr(check_module, "make_encoder", cannot_load)
    monkeypatch.setattr(check_module, "make_nli", cannot_load)
    results = run_checks(replace(cfg, backend="real"), base)
    for prefix in ("dense model", "NLI model"):
        result = by_name(results, prefix)
        assert result.status == FAIL and "no internet" in result.detail


def test_command_line_check_runs_and_builds_a_limited_index(tmp_path, spacy_model):
    cfg_path = tmp_path / "cfg.json"
    Config(
        backend="stub", index_dir=str(tmp_path / "idx"), log_dir=str(tmp_path / "log"), only_chapters=[2]
    ).save(cfg_path)

    def run(*args):
        return subprocess.run(
            [sys.executable, "-m", "verifier", *args], cwd=ROOT, capture_output=True, text=True, timeout=120
        )

    # the flag on the command line overrides the config, so this also tests the flag
    built = run("build-index", "--config", str(cfg_path), "--textbook", str(MINI_TEXTBOOK), "--only-chapters", "2")
    assert built.returncode == 0, built.stderr
    assert "only chapter(s) [2]" in built.stdout

    checked = run("check", "--config", str(cfg_path))
    assert checked.returncode in (0, 1), checked.stderr  # 1 only if a library is missing on this machine
    assert "[WARN] backend: stub" in checked.stdout
    assert "[OK  ] index:" in checked.stdout
    assert "[OK  ] chapter limit" in checked.stdout
