"""Drives the Streamlit page headlessly on the stub backend."""

import pytest

from verifier.config import Config
from verifier.pipeline import ClaimResult, EvidenceItem, RunResult, VerificationPipeline

from conftest import ROOT, build_stub_index

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


@pytest.fixture()
def app(tmp_path, monkeypatch, spacy_model):
    cfg = build_stub_index(tmp_path)
    cfg_path = tmp_path / "config.stub.json"
    cfg.save(cfg_path)
    monkeypatch.setenv("VERIFIER_CONFIG", str(cfg_path))
    # st.cache_resource is keyed by the config path, so every test has its own pipeline
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=90)


def button(at, label):
    return next(b for b in at.button if b.label == label)


def test_page_loads_and_shows_the_stub_banner(app):
    app.run()
    assert not app.exception
    assert any("STUB MODE" in e.value for e in app.error)
    assert button(app, "Verify claims").disabled  # nothing to verify yet


def test_sample_text_can_be_verified_and_shows_evidence(app):
    app.run()
    button(app, "Load sample text").click().run()
    assert app.text_area[0].value.strip()
    button(app, "Verify claims").click().run()
    assert not app.exception
    metrics = {m.label: m.value for m in app.metric}
    assert int(metrics["Claims"]) >= 5
    total = sum(int(metrics[k]) for k in ("Supported", "Contradicted", "Insufficient Evidence"))
    assert total == int(metrics["Claims"])
    assert app.expander, "each claim has an expander with its evidence"
    texts = [m.value for e in app.expander for m in e.markdown] + [c.value for e in app.expander for c in e.caption]
    assert any("Chapter" in x and "p." in x for x in texts), "evidence must show chapter, section and page"


def test_audit_log_tab_lists_the_run_after_verification(app):
    app.run()
    button(app, "Load sample text").click().run()
    button(app, "Verify claims").click().run()
    assert app.selectbox, "the log tab should offer the run that was just written"
    assert len(app.dataframe) >= 3  # summary table, content log, evidence log


def test_missing_index_shows_an_error_not_a_traceback(tmp_path, monkeypatch):
    cfg_path = tmp_path / "c.json"
    Config(backend="stub", index_dir=str(tmp_path / "none"), log_dir=str(tmp_path / "l")).save(cfg_path)
    monkeypatch.setenv("VERIFIER_CONFIG", str(cfg_path))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert any("build-index" in e.value for e in at.error)



def verify_sample(app):
    app.run()
    button(app, "Load sample text").click().run()
    button(app, "Verify claims").click().run()
    assert not app.exception
    assert any(m.label == "Claims" for m in app.metric)


def test_editing_input_removes_old_verification_result(app):
    verify_sample(app)
    app.text_area[0].set_value("A different lesson about triggers.").run()
    assert not app.exception
    assert not app.metric
    assert "result" not in app.session_state
    assert any("Verify claims again" in e.value for e in app.info)
    assert app.selectbox, "historical audit runs must remain available"


def test_failed_retry_does_not_display_previous_result(app, monkeypatch):
    verify_sample(app)

    def fail(self, text):
        raise ValueError("controlled test failure")

    monkeypatch.setattr(VerificationPipeline, "verify", fail)
    button(app, "Verify claims").click().run()
    assert not app.exception
    assert not app.metric
    assert any("Verification failed: controlled test failure" in e.value for e in app.error)
    assert app.selectbox, "a failed retry must not remove past audit runs"


@pytest.mark.parametrize(
    "label, e, c, decisive",
    [
        ("Supported", 0.97, 0.91, "P-S"),
        ("Contradicted", 0.989385, 0.994843, "P-C"),
        ("Insufficient Evidence", 0.95, 0.95, None),
    ],
)
def test_conflict_display_distinguishes_rank_and_decisive_passage(app, monkeypatch, label, e, c, decisive):
    # Inject a deterministic Phase 6 result rather than depending on stub NLI scores.
    def controlled_verify(self, text):
        evidence = []
        for rank, pid, entail, contra, status in [
            (1, "P-N1", 0.01, 0.02, "no_sufficient_evidence"),
            (2, "P-S", e, 0.0, "supporting"),
            (3, "P-C", 0.0, c, "contradicting"),
            (4, "P-N2", 0.02, 0.01, "no_sufficient_evidence"),
            (5, "P-N3", 0.03, 0.01, "no_sufficient_evidence"),
        ]:
            evidence.append(EvidenceItem(
                rank=rank, passage_id=pid, locator="Chapter 5; 5.3.2; p. 209",
                text="Controlled test passage.", bm25=1.0, dense=0.5, fused=0.5,
                entailment=entail, contradiction=contra, neutral=1-entail-contra,
                status=status, is_decisive=(pid == decisive),
            ))
        claim = ClaimResult(
            claim_id="C001", claim=text, sentence=text, source_start=0,
            source_end=len(text), label=label, review_flag=True,
            entailment=e, contradiction=c, reason="Controlled conflict test.",
            latency_ms=1.0, evidence=evidence, conflict_flag=True,
            best_supporting_passage_id="P-S", best_contradicting_passage_id="P-C",
            decisive_passage_id=decisive,
        )
        return RunResult(
            run_id="controlled-conflict", timestamp="2026-01-01T00:00:00+00:00",
            submitted_text=text, pipeline_version=self.pipeline_version,
            tuned=False, backend=self.cfg.backend, extraction_ms=1.0,
            claims=[claim], skipped=[],
        )

    monkeypatch.setattr(VerificationPipeline, "verify", controlled_verify)
    app.run()
    app.text_area[0].set_value("A statement-level trigger executes once per SQL statement.").run()
    button(app, "Verify claims").click().run()
    assert not app.exception
    metrics = {m.label: m.value for m in app.metric}
    assert int(metrics[label]) == 1
    assert int(metrics["Inference conflicts"]) == 1
    assert int(metrics["Flagged for review"]) == 1
    assert int(metrics["Excluded / withheld"]) == 0
    assert any("Inference conflict:" in w.value for w in app.warning)
    summary = app.dataframe[0].value
    assert "Best passage" not in summary.columns
    row = summary.iloc[0]
    assert row["Highest-ranked passage"].startswith("P-N1 (rank 1)")
    assert row["Strongest supporting signal"].startswith("P-S (rank 2)")
    assert row["Strongest contradicting signal"].startswith("P-C (rank 3)")
    if decisive is None:
        assert row["Decisive passage"] == "None"
    else:
        assert row["Decisive passage"].startswith(decisive + " (rank ")
    texts = [m.value for exp in app.expander for m in exp.markdown]
    assert any("P-S" in t and "Supporting signal" in t for t in texts)
    assert any("P-C" in t and "Contradicting signal" in t for t in texts)
    decisive_rows = [t for t in texts if "**Decisive passage**" in t and "**#" in t]
    assert len(decisive_rows) == (0 if decisive is None else 1)
    if decisive is not None:
        assert decisive in decisive_rows[0]


def test_excluded_items_are_not_insufficient_evidence_verdicts(app):
    app.run()
    app.text_area[0].set_value("What is a primary key?").run()
    button(app, "Verify claims").click().run()
    assert not app.exception
    metrics = {m.label: m.value for m in app.metric}
    assert int(metrics["Claims"]) == 0
    assert int(metrics["Insufficient Evidence"]) == 0
    assert int(metrics["Excluded / withheld"]) >= 1
    assert any("No claims completed verification" in e.value for e in app.info)
    assert any(e.label.startswith("Excluded / withheld items") for e in app.expander)


def test_explicit_missing_config_does_not_fall_back(tmp_path, monkeypatch):
    missing = tmp_path / "missing.json"
    monkeypatch.setenv("VERIFIER_CONFIG", str(missing))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert any("Configuration file not found" in e.value for e in at.error)


def test_withheld_candidates_are_grouped_under_their_source_sentence(app):
    # One sentence gives two distinct withheld candidates: the sentence is shown once,
    # each candidate keeps its own line and reason, and the counter counts records.
    sentence = "It stores rows, and it supports indexes."
    app.run()
    app.text_area[0].set_value(sentence).run()
    button(app, "Verify claims").click().run()
    assert not app.exception
    metrics = {m.label: m for m in app.metric}
    assert int(metrics["Claims"].value) == 0
    assert int(metrics["Excluded / withheld"].value) == 2
    assert "2 withheld claim candidate(s)" in metrics["Excluded / withheld"].help
    assert "from 1 source sentence(s)" in metrics["Excluded / withheld"].help
    box = next(e for e in app.expander if e.label.startswith("Excluded / withheld items"))
    assert box.label == "Excluded / withheld items (2 from 1 source sentence(s))"
    assert [t.value for t in box.text] == [sentence]
    candidates = [c.value for c in box.caption if c.value.startswith("Withheld claim candidate:")]
    assert len(candidates) == 2
    assert "It stores rows." in candidates[0] and "It supports indexes." in candidates[1]


def test_claim_expander_does_not_show_context_added_notes(app):
    app.run()
    button(app, "Load sample text").click().run()
    button(app, "Verify claims").click().run()
    assert not app.exception
    assert not any("Context added" in c.value for e in app.expander for c in e.caption)
