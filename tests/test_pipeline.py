"""End-to-end tests on the stub backend. They check the wiring, not the quality of the labels."""

import json
import subprocess
import sys

import pytest

from verifier.config import Config
from verifier.decision import LABELS
from verifier.pipeline import VerificationPipeline

from conftest import ROOT, SAMPLE_TEXT, MINI_TEXTBOOK, build_stub_index

TEXT = SAMPLE_TEXT.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def pipeline(stub_workspace, spacy_model):
    cfg, out = stub_workspace
    return VerificationPipeline.from_config(cfg, out)


def test_run_produces_claims_with_evidence_and_locators(pipeline):
    result = pipeline.verify(TEXT)
    assert len(result.claims) >= 5
    assert [c.claim_id for c in result.claims] == [f"C{i:03d}" for i in range(1, len(result.claims) + 1)]
    for claim in result.claims:
        assert claim.label in LABELS
        assert len(claim.evidence) == pipeline.cfg.top_k
        assert [e.rank for e in claim.evidence] == list(range(1, pipeline.cfg.top_k + 1))
        assert all("Chapter" in e.locator and "p" in e.locator for e in claim.evidence)
        assert claim.latency_ms > 0
        assert claim.review_flag == (
            claim.label != "Supported"
            or claim.conflict_flag
            or bool(claim.warnings)
        )
    assert sum(result.counts().values()) == len(result.claims)


def test_content_is_never_rewritten(pipeline):
    text = "  A relation has a primary key.  "
    result = pipeline.verify(text)
    assert result.submitted_text == text.strip()
    for claim in result.claims:
        assert result.submitted_text[claim.source_start : claim.source_end] == claim.sentence


def test_evidence_status_matches_individual_scores(pipeline):
    for claim in pipeline.verify(TEXT).claims:
        for ev in claim.evidence:
            if ev.entailment >= pipeline.cfg.tau_entail and ev.entailment > ev.contradiction:
                expected = "supporting"
            elif ev.contradiction >= pipeline.cfg.tau_contra and ev.contradiction > ev.entailment:
                expected = "contradicting"
            else:
                expected = "no_sufficient_evidence"
            assert ev.status == expected
        decisive = [ev for ev in claim.evidence if ev.is_decisive]
        if claim.label == "Insufficient Evidence":
            assert not decisive and claim.decisive_passage_id is None
        else:
            assert len(decisive) == 1
            assert decisive[0].passage_id == claim.decisive_passage_id
            assert decisive[0].status == ("supporting" if claim.label == "Supported" else "contradicting")


def test_both_logs_are_written_and_linked(fresh_workspace, spacy_model):
    cfg, out = fresh_workspace
    pipe = VerificationPipeline.from_config(cfg, out)
    result = pipe.verify(TEXT)
    logs = pipe.logs
    claim_rows = logs.read_claims(result.run_id)
    evidence_rows = logs.read_evidence(result.run_id)
    assert [r["claim_id"] for r in claim_rows] == [c.claim_id for c in result.claims]
    assert len(evidence_rows) == len(result.claims) * cfg.top_k
    assert {r["claim_id"] for r in evidence_rows} == {r["claim_id"] for r in claim_rows}
    assert {r["predicted_label"] for r in claim_rows} <= set(LABELS)
    # Table 3.8 fields are present in each log
    assert {"extracted_claim", "predicted_label", "review_flag", "latency_ms", "pipeline_version"} <= set(claim_rows[0])
    assert {"passage_id", "chapter", "section", "page_start", "retrieval_rank", "fused_score",
            "nli_entailment", "nli_contradiction", "evidence_status", "reason"} <= set(evidence_rows[0])


def test_evidence_log_does_not_contain_textbook_text(fresh_workspace, spacy_model):
    cfg, out = fresh_workspace
    pipe = VerificationPipeline.from_config(cfg, out)
    result = pipe.verify(TEXT)
    evidence_bytes = pipe.logs.evidence_path.read_bytes()
    for item in result.claims[0].evidence:
        assert item.text[:60].encode() not in evidence_bytes
    assert TEXT[:40].encode() not in evidence_bytes


def test_empty_and_oversized_input_are_rejected(pipeline):
    with pytest.raises(ValueError, match="no text"):
        pipeline.verify("   ")
    with pytest.raises(ValueError, match="longer than"):
        pipeline.verify("x" * (pipeline.cfg.max_input_chars + 1))


def test_text_without_claims_gives_an_empty_run(pipeline):
    result = pipeline.verify("What is a primary key?")
    assert result.claims == [] and result.skipped


def test_same_input_gives_same_labels(pipeline):
    first = [(c.claim, c.label, [e.passage_id for e in c.evidence]) for c in pipeline.verify(TEXT).claims]
    second = [(c.claim, c.label, [e.passage_id for e in c.evidence]) for c in pipeline.verify(TEXT).claims]
    assert first == second


def test_result_is_json_serialisable(pipeline):
    json.dumps(pipeline.verify(TEXT).to_dict())


def test_version_string_names_the_backend_and_changes_with_the_config(stub_workspace, spacy_model):
    cfg, out = stub_workspace
    a = VerificationPipeline.from_config(cfg, out).pipeline_version
    b = VerificationPipeline.from_config(Config(**{**cfg.to_dict(), "alpha": 0.7}), out).pipeline_version
    assert "stub" in a and a != b


def test_index_built_with_a_different_encoder_is_refused(fresh_workspace):
    cfg, out = fresh_workspace
    manifest_path = out / "index" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["encoder"] = "sentence-transformers/all-MiniLM-L6-v2"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="rebuild the index"):
        VerificationPipeline.from_config(cfg, out)


def test_missing_index_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="build-index"):
        VerificationPipeline.from_config(Config(backend="stub", index_dir="nowhere"), tmp_path)


def test_config_rejects_unknown_keys_and_bad_values(tmp_path):
    bad = tmp_path / "c.json"
    bad.write_text(json.dumps({"alpa": 0.5}))
    with pytest.raises(ValueError, match="unknown config keys"):
        Config.load(bad)
    with pytest.raises(ValueError):
        Config(alpha=1.5)
    with pytest.raises(ValueError):
        Config(tau_entail=0.3)
    with pytest.raises(ValueError):
        Config(backend="magic")


def test_command_line_end_to_end(tmp_path, spacy_model):
    cfg_path = tmp_path / "cfg.json"
    Config(backend="stub", index_dir=str(tmp_path / "idx"), log_dir=str(tmp_path / "log")).save(cfg_path)

    def run(*args):
        return subprocess.run(
            [sys.executable, "-m", "verifier", *args], cwd=ROOT, capture_output=True, text=True, timeout=120
        )

    built = run("build-index", "--config", str(cfg_path), "--textbook", str(MINI_TEXTBOOK))
    assert built.returncode == 0, built.stderr
    assert "Passages per chapter" in built.stdout

    verified = run("verify", "--config", str(cfg_path), "--file", str(SAMPLE_TEXT), "--json")
    assert verified.returncode == 0, verified.stderr
    payload = json.loads(verified.stdout[verified.stdout.index("{"):])
    assert payload["backend"] == "stub" and payload["claims"]

    shown = run("show-log", "--config", str(cfg_path))
    assert shown.returncode == 0 and payload["run_id"] in shown.stdout


def test_parser_warning_allows_verification_but_requires_review(
    pipeline, monkeypatch
):
    from verifier.extract import (
        ExtractedClaim,
        ExtractionResult
    )

    text = "A row-level trigger executes once for each affected row."

    extracted = ExtractedClaim(
        text=text,
        sentence=text,
        source_start=0,
        source_end=len(text),
        warnings=[
            "the parser found no clear subject or verb; check this claim"
        ]
    )

    monkeypatch.setattr(
        pipeline.extractor,
        "extract",
        lambda text: ExtractionResult(
            claims=[extracted],
            skipped=[]
        )
    )

    result = pipeline.verify(text)

    assert len(result.claims) == 1
    assert result.claims[0].claim == text
    assert result.claims[0].review_flag is True
    assert result.claims[0].warnings
    assert len(result.claims[0].evidence) == pipeline.cfg.top_k

def test_ambiguous_claim_requires_manual_review(pipeline):
    result = pipeline.verify(
        "A relation has a primary key. It must be unique."
    )

    assert len(result.claims) == 1

    assert result.claims[0].claim == (
        "A relation has a primary key."
    )

    assert any(
        item.text == "It must be unique."
        and "Manual review required" in item.reason
        for item in result.skipped
    )


@pytest.mark.parametrize("e,c,expected_label", [
    (0.98, 0.95, "Supported"),
    (0.95, 0.98, "Contradicted"),
    (0.95, 0.95, "Insufficient Evidence"),
])
def test_conflicting_passages_are_reported_and_logged(pipeline, monkeypatch, e, c, expected_label):
    from verifier.extract import ExtractedClaim, ExtractionResult
    from verifier.nli import NLIScores

    text = "A statement-level trigger executes once per SQL statement."
    extracted = ExtractedClaim(text=text, sentence=text, source_start=0, source_end=len(text))
    monkeypatch.setattr(pipeline.extractor, "extract", lambda _: ExtractionResult(claims=[extracted], skipped=[]))
    calls = []

    def score(premises, hypothesis):
        calls.append((len(premises), hypothesis))
        assert len(premises) == 5
        return [NLIScores(e, 0.01, 1-e-0.01), NLIScores(0.01, c, 1-c-0.01),
                NLIScores(0.85, 0.05, 0.10), NLIScores(0.05, 0.85, 0.10),
                NLIScores(0.10, 0.10, 0.80)]

    monkeypatch.setattr(pipeline.nli, "score", score)
    result = pipeline.verify(text)
    claim, = result.claims
    assert calls == [(5, text)]
    assert claim.label == expected_label
    assert claim.conflict_flag is True and claim.review_flag is True
    assert claim.warnings == []
    assert claim.entailment == e and claim.contradiction == c
    assert [ev.status for ev in claim.evidence] == [
        "supporting", "contradicting", "supporting", "contradicting", "no_sufficient_evidence"]
    assert claim.best_supporting_passage_id == claim.evidence[0].passage_id
    assert claim.best_contradicting_passage_id == claim.evidence[1].passage_id
    decisive = (claim.evidence[0] if expected_label == "Supported" else
                claim.evidence[1] if expected_label == "Contradicted" else None)
    assert claim.decisive_passage_id == (decisive.passage_id if decisive else None)
    assert [ev for ev in claim.evidence if ev.is_decisive] == ([decisive] if decisive else [])
    row, = pipeline.logs.read_claims(result.run_id)
    for key in ("conflict_flag", "review_flag", "entailment", "contradiction", "reason",
                "best_supporting_passage_id", "best_contradicting_passage_id", "decisive_passage_id"):
        assert row[key] == getattr(claim, key)
    assert row["predicted_label"] == claim.label
    for ev, logged in zip(claim.evidence, pipeline.logs.read_evidence(result.run_id)):
        assert logged["passage_id"] == ev.passage_id
        assert logged["evidence_status"] == ev.status
        assert logged["is_decisive"] == ev.is_decisive
        assert logged["reason"] == claim.reason
    payload = result.to_dict()["claims"][0]
    assert payload["conflict_flag"] is True
    assert payload["decisive_passage_id"] == claim.decisive_passage_id


# --- warning routing and withheld-candidate reporting (pre-evaluation correction) ----------

def _fixed_extraction(pipeline, monkeypatch, claims):
    from verifier.extract import ExtractionResult

    monkeypatch.setattr(pipeline.extractor, "extract", lambda _: ExtractionResult(claims=list(claims), skipped=[]))


def test_pipeline_and_extractor_share_one_warning_definition():
    import inspect

    from verifier import extract as extract_module
    from verifier import pipeline as pipeline_module

    assert pipeline_module.NON_BLOCKING_WARNINGS is extract_module.NON_BLOCKING_WARNINGS
    assert extract_module.PARSER_WARNING in extract_module.NON_BLOCKING_WARNINGS
    # no second copy of the message text that could drift out of step
    assert extract_module.PARSER_WARNING not in inspect.getsource(pipeline_module)


def test_parser_only_warning_from_the_shared_constant_is_verified_and_flagged(pipeline, monkeypatch):
    from verifier.extract import PARSER_WARNING, ExtractedClaim

    text = "A row-level trigger executes once for each affected row."
    _fixed_extraction(pipeline, monkeypatch, [
        ExtractedClaim(text, text, 0, len(text), warnings=[PARSER_WARNING])])
    result = pipeline.verify(text)
    claim, = result.claims
    assert claim.review_flag is True and claim.warnings == [PARSER_WARNING]
    assert len(claim.evidence) == pipeline.cfg.top_k
    assert result.skipped == []


@pytest.mark.parametrize("warnings", [
    ["Reference 'It' requires manual confirmation"],
    ["Reference 'It' requires manual confirmation", "the parser found no clear subject or verb; check this claim"],
    ["the parser found no clear subject or verb; check this claim", "Possible compound claim; manual decomposition required"],
])
def test_meaning_warning_withholds_the_claim_even_with_a_parser_warning(pipeline, monkeypatch, warnings):
    from verifier.extract import PARSER_WARNING, ExtractedClaim

    text = "It can be used to retrieve query results."
    _fixed_extraction(pipeline, monkeypatch, [ExtractedClaim(text, text, 0, len(text), warnings=list(warnings))])
    calls = []
    monkeypatch.setattr(pipeline.nli, "score", lambda *a: calls.append(a))
    result = pipeline.verify(text)
    assert result.claims == [] and calls == []  # never reached retrieval scoring or NLI
    withheld, = result.skipped
    assert withheld.claim == text and withheld.text == text
    blocking = [w for w in warnings if w != PARSER_WARNING]
    assert withheld.reason == "Manual review required: " + "; ".join(blocking)
    assert pipeline.logs.read_claims(result.run_id) == []


def test_distinct_candidates_from_one_sentence_stay_distinct_records(fresh_workspace, spacy_model):
    # Real parser: one sentence, two coordinated clauses, each with its own unresolved "it".
    cfg, out = fresh_workspace
    pipe = VerificationPipeline.from_config(cfg, out)
    text = "It stores rows, and it supports indexes."
    result = pipe.verify(text)
    assert result.claims == []
    assert [s.claim for s in result.skipped] == ["It stores rows.", "It supports indexes."]
    assert {s.text for s in result.skipped} == {text}
    assert {(s.source_start, s.source_end) for s in result.skipped} == {(0, len(text))}
    assert "'It'" in result.skipped[0].reason and "'it'" in result.skipped[1].reason
    # counts distinguish records (candidates) from source sentences
    assert len(result.withheld_candidates()) == 2
    assert result.skipped_source_sentences() == 1


def test_same_sentence_text_at_different_positions_is_not_collapsed(pipeline, monkeypatch):
    from verifier.extract import ExtractedClaim

    sentence = "It stores rows."
    text = f"{sentence} {sentence}"
    warn = ["Reference 'It' requires manual confirmation"]
    _fixed_extraction(pipeline, monkeypatch, [
        ExtractedClaim(sentence, sentence, 0, len(sentence), warnings=warn),
        ExtractedClaim(sentence, sentence, len(sentence) + 1, len(text), warnings=warn),
    ])
    result = pipeline.verify(text)
    assert len(result.skipped) == 2
    assert result.skipped_source_sentences() == 2
    for item in result.skipped:
        assert result.submitted_text[item.source_start:item.source_end] == item.text


def test_screened_sentences_are_not_counted_as_withheld_candidates(pipeline):
    result = pipeline.verify("What is a primary key? Define a primary key.")
    assert result.claims == [] and len(result.skipped) == 2
    assert all(item.claim is None for item in result.skipped)
    assert result.withheld_candidates() == []
    assert result.skipped_source_sentences() == 2


def test_relative_clause_claim_now_reaches_verification(fresh_workspace, spacy_model):
    # Previously withheld because of the relative "that". Reaching verification says
    # nothing about the label: the stub backend's label is not checked here.
    cfg, out = fresh_workspace
    pipe = VerificationPipeline.from_config(cfg, out)
    text = "A primary key is an attribute that uniquely identifies a tuple."
    result = pipe.verify(text)
    assert result.skipped == []
    claim, = result.claims
    assert claim.claim == text and claim.warnings == []
    assert len(claim.evidence) == cfg.top_k
    row, = pipe.logs.read_claims(result.run_id)
    assert row["extracted_claim"] == text
    assert len(pipe.logs.read_evidence(result.run_id)) == cfg.top_k


def test_skipped_records_serialise_with_the_candidate_field(pipeline):
    payload = pipeline.verify("A relation has a primary key. It must be unique.").to_dict()
    withheld = [s for s in payload["skipped"] if s["claim"] is not None]
    assert withheld and withheld[0]["claim"] == "It must be unique."
    assert set(payload["skipped"][0]) == {"text", "reason", "source_start", "source_end", "claim"}


def test_version_marks_runs_made_after_the_fixed_baseline(pipeline):
    # Runs made with the corrected extractor must be distinguishable in the audit logs
    # from runs of the v0.1.0-fixed-baseline code, whose version ended in "+phase6".
    assert pipeline.pipeline_version.endswith("+phase6+pre-eval-fix1")
