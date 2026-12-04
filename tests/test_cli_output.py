"""The verify command lists every retrieved passage and marks the one that decided the label."""

import subprocess
import sys

from conftest import MINI_TEXTBOOK, ROOT, SAMPLE_TEXT
from verifier.config import Config


def _run(*args):
    return subprocess.run([sys.executable, "-m", "verifier", *args], cwd=ROOT, capture_output=True, text=True, timeout=120)


def test_verify_lists_all_passages_and_marks_the_deciding_one(tmp_path, spacy_model):
    cfg_path = tmp_path / "cfg.json"
    Config(backend="stub", index_dir=str(tmp_path / "idx"), log_dir=str(tmp_path / "log")).save(cfg_path)
    assert _run("build-index", "--config", str(cfg_path), "--textbook", str(MINI_TEXTBOOK)).returncode == 0

    plain = _run("verify", "--config", str(cfg_path), "--file", str(SAMPLE_TEXT))
    assert plain.returncode == 0, plain.stderr
    assert "top 5 passages" in plain.stdout
    assert "<== highest E" in plain.stdout

    with_text = _run("verify", "--config", str(cfg_path), "--file", str(SAMPLE_TEXT), "--show-text")
    assert with_text.returncode == 0, with_text.stderr
    assert len(with_text.stdout) > len(plain.stdout), "--show-text adds the passage text"
    assert "decided the label" in with_text.stdout


def test_build_index_prints_sections_and_reports_what_was_left_out(tmp_path):
    cfg_path = tmp_path / "cfg.json"
    Config(backend="stub", index_dir=str(tmp_path / "idx"), log_dir=str(tmp_path / "log")).save(cfg_path)
    built = _run("build-index", "--config", str(cfg_path), "--textbook", str(MINI_TEXTBOOK), "--exclude-sections", "ACID")
    assert built.returncode == 0, built.stderr
    assert "Passages per section" in built.stdout
    assert "sections left out (ACID)" in built.stdout
    assert "3.1 ACID Properties" in built.stdout.split("sections left out")[1].split("\n")[0]
    assert "unicode normalisation (ligatures): on" in built.stdout
    listing = built.stdout.split("Passages per section")[1]
    assert "Concurrency Control" in listing and "ACID Properties" not in listing


MINUS = "−"


def _build_minus_index(tmp_path):
    """An index whose textbook has the U+2212 minus sign that crashed Windows pipes (cp1252)."""
    book = tmp_path / "minus_book.txt"
    book.write_text(MINI_TEXTBOOK.read_text(encoding="utf-8").replace(" is ", f" {MINUS} "), encoding="utf-8")
    cfg_path = tmp_path / "cfg.json"
    Config(backend="stub", index_dir=str(tmp_path / "idx"), log_dir=str(tmp_path / "log")).save(cfg_path)
    assert _run("build-index", "--config", str(cfg_path), "--textbook", str(book)).returncode == 0
    return cfg_path


def test_piped_output_survives_a_console_that_cannot_encode_the_text(tmp_path, spacy_model):
    import os

    cfg_path = _build_minus_index(tmp_path)
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}  # what a Windows pipe uses
    done = subprocess.run(
        [sys.executable, "-m", "verifier", "verify", "--config", str(cfg_path), "--file", str(SAMPLE_TEXT), "--show-text"],
        cwd=ROOT, capture_output=True, env=env, timeout=120,
    )
    assert done.returncode == 0, done.stderr.decode("cp1252", "replace")
    assert b"UnicodeEncodeError" not in done.stderr
    assert b"?" in done.stdout, "the character the pipe cannot show is replaced, not fatal"


def test_verify_out_writes_a_utf8_report_with_the_original_characters(tmp_path, spacy_model):
    cfg_path = _build_minus_index(tmp_path)
    out = tmp_path / "reports" / "out.txt"  # the folder does not exist yet
    done = _run("verify", "--config", str(cfg_path), "--file", str(SAMPLE_TEXT), "--show-text", "--out", str(out))
    assert done.returncode == 0, done.stderr
    assert "Report saved to" in done.stdout and "Counts:" in done.stdout
    text = out.read_text(encoding="utf-8")
    assert MINUS in text, "the file keeps the exact characters of the textbook"
    assert "top 5 passages" in text and "decided the label" in text
    assert "C001" in text and "Counts:" in text


def test_verify_out_works_with_json(tmp_path, spacy_model):
    import json

    cfg_path = _build_minus_index(tmp_path)
    out = tmp_path / "out.json"
    done = _run("verify", "--config", str(cfg_path), "--file", str(SAMPLE_TEXT), "--json", "--out", str(out))
    assert done.returncode == 0, done.stderr
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["claims"], "the saved file is valid JSON"
