"""Streamlit interface for the proof of concept.

Run:  streamlit run app.py
Use a different configuration with:  VERIFIER_CONFIG=config.stub.json streamlit run app.py
"""

from __future__ import annotations

import json
import os
import statistics
from pathlib import Path

import pandas as pd
import streamlit as st

from verifier.audit import AuditLogs
from verifier.config import Config
from verifier.decision import CONTRADICTED, INSUFFICIENT, SUPPORTED
from verifier.extract import SkippedSentence
from verifier.pipeline import ClaimResult, VerificationPipeline

BASE = Path(__file__).resolve().parent
CONFIG_FILE = os.environ.get("VERIFIER_CONFIG", "config.json")
SAMPLE = BASE / "samples" / "sample_ai_text.txt"

st.set_page_config(page_title="Claim Verification POC", layout="wide")


@st.cache_resource(show_spinner="Loading the index and models...")
def load_pipeline(config_file: str) -> VerificationPipeline:
    path = BASE / config_file
    if not path.exists() and "VERIFIER_CONFIG" in os.environ:
        raise FileNotFoundError(f"Configuration file not found: {path}")
    cfg = Config.load(path) if path.exists() else Config()
    return VerificationPipeline.from_config(cfg, BASE)


def show_table(frame: pd.DataFrame) -> None:
    """Full-width table; newer Streamlit uses width="stretch", older versions use_container_width."""
    try:
        st.dataframe(frame, hide_index=True, width="stretch")
    except TypeError:
        st.dataframe(frame, hide_index=True, use_container_width=True)


def label_markup(label: str) -> str:
    return {
        SUPPORTED: ":green[**Supported**]",
        CONTRADICTED: ":red[**Contradicted**]",
        INSUFFICIENT: ":orange[**Insufficient Evidence**]",
    }[label]


STATUS_LABELS = {
    "supporting": "Supporting signal",
    "contradicting": "Contradicting signal",
    "no_sufficient_evidence": "No sufficient evidence signal",
    "retrieved": "Retrieved (legacy status)",
}


def passage_reference(claim: ClaimResult, passage_id: str | None) -> str:
    """Show the model-selected identifier and its retrieval rank, not a truth judgment."""
    if passage_id is None:
        return "None"
    for item in claim.evidence:
        if item.passage_id == passage_id:
            return f"{passage_id} (rank {item.rank}) — {item.locator}"
    return passage_id


try:
    pipeline = load_pipeline(CONFIG_FILE)
except (FileNotFoundError, ValueError, RuntimeError) as error:
    st.title("Claim Verification POC")
    st.error(str(error))
    st.stop()

cfg = pipeline.cfg
st.title("Claim Verification POC")
st.caption(
    f"Checks the claims in AI-generated text against one textbook only: "
    f"{cfg.textbook_id}, {cfg.edition} edition. Labels and evidence relationships are model predictions "
    "against the indexed textbook, not independently confirmed facts. Insufficient Evidence does not mean a claim is false."
)
if cfg.backend == "stub":
    st.error(
        "STUB MODE: no pretrained models are loaded. Labels only check that the software is wired "
        "together and must not be reported as results."
    )
elif not cfg.tuned:
    st.warning(
        "The fusion weight and the NLI thresholds are placeholder defaults. Replace them with the "
        "validation-selected values in the configuration file before any reported run."
    )

with st.sidebar:
    st.header("Active settings")
    st.caption(f"Configuration: {CONFIG_FILE}")
    st.write(f"Index: `{cfg.index_dir}`")
    st.write(f"Permitted chapters: {', '.join(map(str, cfg.only_chapters)) if cfg.only_chapters else 'All indexed chapters'}")
    st.write(f"Backend: **{cfg.backend}**")
    st.write(f"Passages indexed: **{len(pipeline.passages)}**")
    st.write(f"Dense model: `{cfg.dense_model}`" if cfg.backend == "real" else "Dense model: stub")
    st.write(f"NLI model: `{cfg.nli_model}`" if cfg.backend == "real" else "NLI model: stub")
    st.write(f"BM25 weight (alpha): **{cfg.alpha}**")
    st.write(f"Thresholds: entailment **{cfg.tau_entail}**, contradiction **{cfg.tau_contra}**")
    st.write(f"Passages per claim: **{cfg.top_k}**")
    st.caption(f"Version: {pipeline.pipeline_version}")
    st.caption("Parameters are fixed here. Restart Streamlit after changing the configuration or index.")

verify_tab, logs_tab = st.tabs(["Verify", "Audit logs"])

with verify_tab:
    if "text" not in st.session_state:
        st.session_state["text"] = ""
    left, right = st.columns([3, 1])
    with right:
        if st.button("Load sample text", disabled=not SAMPLE.exists()):
            st.session_state["text"] = SAMPLE.read_text(encoding="utf-8")
            st.rerun()
        uploaded = st.file_uploader("or upload a .txt file", type=["txt"], label_visibility="visible")
        if uploaded is None:
            st.session_state.pop("uploaded_content", None)
        else:
            content = uploaded.getvalue().decode("utf-8", errors="replace")
            if content != st.session_state.get("uploaded_content"):
                st.session_state["uploaded_content"] = content
                st.session_state["text"] = content
                st.rerun()
    with left:
        st.text_area(
            "AI-generated lesson, explanation or quiz text",
            key="text",
            height=220,
            max_chars=cfg.max_input_chars,
        )
    current_text = st.session_state["text"].strip()
    previous = st.session_state.get("result")
    if previous is not None and (
        previous.submitted_text != current_text
        or previous.pipeline_version != pipeline.pipeline_version
    ):
        st.session_state.pop("result", None)
        st.info("Input or pipeline changed. Verify claims again to see current results.")

    if st.button("Verify claims", type="primary", disabled=not current_text):
        # Never leave an old report visible after an unsuccessful repeat attempt.
        st.session_state.pop("result", None)
        with st.spinner("Extracting claims and checking them against the textbook..."):
            try:
                st.session_state["result"] = pipeline.verify(current_text)
            except (ValueError, RuntimeError, OSError) as error:
                st.error(f"Verification failed: {error}")

    result = st.session_state.get("result")
    if result is not None:
        counts = result.counts()
        flagged = sum(c.review_flag for c in result.claims)
        conflicts = sum(c.conflict_flag for c in result.claims)
        latencies = [c.latency_ms for c in result.claims]
        cols = st.columns(4)
        cols[0].metric("Claims", len(result.claims), help="Evaluated claims only; excludes withheld items.")
        cols[1].metric("Supported", counts[SUPPORTED])
        cols[2].metric("Contradicted", counts[CONTRADICTED])
        cols[3].metric("Insufficient Evidence", counts[INSUFFICIENT])
        cols = st.columns(4)
        cols[0].metric("Flagged for review", flagged, help="Evaluated claims only; includes some Supported claims.")
        cols[1].metric("Inference conflicts", conflicts)
        withheld = len(result.withheld_candidates())
        cols[2].metric(
            "Excluded / withheld",
            len(result.skipped),
            help=(
                f"Items not evaluated by NLI: {withheld} withheld claim candidate(s) and "
                f"{len(result.skipped) - withheld} screened-out sentence(s), from "
                f"{result.skipped_source_sentences()} source sentence(s). Not necessarily atomic claims."
            ),
        )
        cols[3].metric("Median ms per claim", f"{statistics.median(latencies):.0f}" if latencies else "-")
        st.caption(
            f"Run ID {result.run_id}. Claim extraction took {result.extraction_ms:.0f} ms. "
            "Contradicted and Insufficient Evidence claims, inference conflicts, and evaluated claims "
            "with extraction warnings are flagged for instructor review. "
            "A conflict flag indicates opposing model scores, not proof of contradictory textbook facts. "
            "The tool does not correct or rewrite content."
        )

        if result.claims:
            show_table(
                pd.DataFrame(
                    {
                        "Claim ID": [c.claim_id for c in result.claims],
                        "Label": [c.label for c in result.claims],
                        "Review": ["Review" if c.review_flag else "" for c in result.claims],
                        "Claim": [c.claim for c in result.claims],
                        "Inference conflict": ["Yes" if c.conflict_flag else "No" for c in result.claims],
                        "Highest-ranked passage": [
                            passage_reference(c, min(c.evidence, key=lambda e: e.rank).passage_id)
                            if c.evidence else "None" for c in result.claims
                        ],
                        "Strongest supporting signal": [passage_reference(c, c.best_supporting_passage_id) for c in result.claims],
                        "Strongest contradicting signal": [passage_reference(c, c.best_contradicting_passage_id) for c in result.claims],
                        "Decisive passage": [passage_reference(c, c.decisive_passage_id) for c in result.claims],
                    }
                )
            )
        else:
            st.info("No claims completed verification. This is not an Insufficient Evidence verdict.")

        for claim in result.claims:
            conflict_title = " | Inference conflict" if claim.conflict_flag else ""
            with st.expander(f"{claim.claim_id}: {claim.label}{conflict_title}  |  {claim.claim}", expanded=claim.review_flag):
                st.markdown(f"{label_markup(claim.label)}" + ("  •  **Flag for instructor review**" if claim.review_flag else ""))
                if claim.conflict_flag:
                    st.warning("Inference conflict: both maximum NLI scores reach their thresholds. Manual review required.")
                st.write(claim.claim)
                st.caption(f"Maximum entailment: {claim.entailment:.6f} | Maximum contradiction: {claim.contradiction:.6f}")
                st.write(f"Strongest supporting signal: {passage_reference(claim, claim.best_supporting_passage_id)}")
                st.write(f"Strongest contradicting signal: {passage_reference(claim, claim.best_contradicting_passage_id)}")
                st.write(f"Decisive passage: {passage_reference(claim, claim.decisive_passage_id)}")
                st.caption(f"From the sentence: {claim.sentence}")
                for warning in claim.warnings:
                    st.warning(warning)
                st.caption(claim.reason)
                for item in sorted(claim.evidence, key=lambda e: e.rank):
                    status = STATUS_LABELS.get(item.status, item.status.replace("_", " "))
                    decisive = "  —  **Decisive passage**" if item.is_decisive else ""
                    st.markdown(
                        f"**#{item.rank}  {item.passage_id}**  —  {item.locator}  —  *{status}*{decisive}"
                    )
                    st.caption(
                        f"BM25 {item.bm25:.2f}  |  dense {item.dense:.2f}  |  fused {item.fused:.2f}  |  "
                        f"entailment {item.entailment:.6f}  |  contradiction {item.contradiction:.6f}  |  "
                        f"neutral {item.neutral:.6f}"
                    )
                    st.text(item.text)

        if result.skipped:
            n_sentences = result.skipped_source_sentences()
            with st.expander(
                f"Excluded / withheld items ({len(result.skipped)} from {n_sentences} source sentence(s))",
                expanded=True,
            ):
                st.caption("These items did not complete verification and are not counted as Insufficient Evidence claims.")
                # Show each source sentence once (keyed by position, so a repeated sentence
                # elsewhere stays separate), then every distinct item taken from it.
                groups: dict[tuple[int, int], list[SkippedSentence]] = {}
                for skipped in result.skipped:
                    groups.setdefault((skipped.source_start, skipped.source_end), []).append(skipped)
                for (start, end), items in groups.items():
                    sentence = result.submitted_text[start:end] or items[0].text
                    st.text(sentence)
                    for skipped in items:
                        if skipped.claim is not None:
                            st.caption(f"Withheld claim candidate: {skipped.claim} — {skipped.reason}")
                        elif skipped.text != sentence:
                            st.caption(f"Excluded part: {skipped.text} — {skipped.reason}")
                        else:
                            st.caption(skipped.reason)

        st.download_button(
            "Download this run as JSON",
            data=json.dumps(result.to_dict(), indent=2, ensure_ascii=False),
            file_name=f"{result.run_id}.json",
            mime="application/json",
        )

with logs_tab:
    st.write(
        "Two separate logs are kept. They are joined only by the run ID and the claim ID, and the "
        "evidence log stores passage identifiers and scores, not textbook text. "
        "Blank Phase 6 fields in historical rows mean not recorded, not false. "
        "Evidence statuses and decisive flags describe model predictions."
    )
    logs: AuditLogs = pipeline.logs
    runs = logs.list_runs(50)
    if not runs:
        st.info("No runs have been logged yet.")
    else:
        choice = st.selectbox(
            "Run",
            [r["verification_run_id"] for r in runs],
            format_func=lambda rid: next(
                f"{r['verification_run_id']}  ({r['n_claims']} claims)" for r in runs if r["verification_run_id"] == rid
            ),
        )
        run_row = logs.read_run(choice)
        st.subheader("Content Examination Log")
        st.caption(f"Submitted text hash: {run_row['text_hash']}  |  version: {run_row['pipeline_version']}")
        show_table(pd.DataFrame(logs.read_claims(choice)))
        with st.expander("Submitted text"):
            st.text(run_row["submitted_text"])
        st.subheader("Source Evidence Log")
        show_table(pd.DataFrame(logs.read_evidence(choice)))
