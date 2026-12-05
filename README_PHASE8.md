# Phase 8 pilot diagnostic package

Additive files only; do not overwrite any verifier/ or tests/ source. Extract at repository root.
Run in the existing .venv, from the repository root. Keep config.phase4.json unchanged.
The runner checks the canonical SHA-256 of the uploaded 191-passage corpus, the textbook hash in the manifest,
embedding dimensions, backend, models, Top-5 and original untuned parameters. It cannot authenticate the original
PDF or the association of each embedding row with its passage; preserve the existing corrected index.

## Scope: atomic claims only, not extraction
The runner deliberately evaluates preconstructed atomic claims (pilot_claims.jsonl) and never runs spaCy claim
extraction or the pipeline's withholding step. Its results therefore measure retrieval, NLI and the Eq. 3.11
decision only; they say nothing about extraction quality or how many claims end-to-end runs withhold.
For the same reason, the pre-evaluation extraction corrections made after the v0.1.0-fixed-baseline tag
(commit 1d6eb49; see README.md) do not change what this runner computes: it calls the same Retriever, NLI
model and decide function with the same configuration. The existing Phase 8 results were not rerun after
those corrections, and none needs to be for that reason. Formal parameter tuning and held-out evaluation remain pending.

## Files
- diagnose_phase8.py: retrieval-only, selected-passage NLI, full direct atomic-claim and combined modes.
- data/benchmarks/phase8/pilot_claims.jsonl: 40 candidate atomic claims, shuffled IDs.
- pilot_draft_key.jsonl (same folder): constructor-only suggestions; NOT gold. Ten topic groups,
  10 per construction category. Keep this away from annotators until independent judgments are complete.
- annotation_template.jsonl (same folder): blank labels and evidence arrays; copy twice.
  This file contains the claim texts but not proposed labels, categories or model outputs.

## Smoke test (8 claims, two of each construction category)
python -m py_compile diagnose_phase8.py
python diagnose_phase8.py --mode all --references data/benchmarks/phase8/pilot_draft_key.jsonl --draft --limit 8 --out data/results/phase8/smoke_draft.json

No accuracy/recall/F1/FAR are computed with draft references. Raw model predictions are for debugging only.
All mode runs retrieval and full verification once (five NLI pairs per claim), then a separate batch of
human-selected (or draft-selected) passage pairs. Do not expose these predictions to annotators before their decisions.

## Annotation protocol
1. Two non-constructor annotators independently read the claims and the complete permitted Chapter 5 corpus.
   Give each their own copy of annotation_template.jsonl plus pilot_claims.jsonl and the corpus/textbook.
   Do not show draft key or outputs. Label Supported, Contradicted or Insufficient Evidence.
2. For S/C, list IDs of all identified relevant sufficient supporting/refuting passages. The pilot requires
   at least one individually sufficient passage per S/C claim. For I, leave relevant_passage_ids empty;
   lack of evidence requires checking all allowed material, not merely a failed keyword search.
3. Annotate the relationship of each listed passage separately in pairs, e.g.
   [{"passage_id":"P-00023","relation":"entailment"}]. For I include at least one topical but neutral passage.
   For S/C include the relevant IDs in pairs; optionally add independently labeled hard neutral examples.
   Pair labels are entailment, contradiction, neutral. Include a rationale with page references; no model scores.
4. Save separate originals, compute Cohen's kappa on independent claim labels, adjudicate disagreements
   with instructor input if possible. Retain annotation histories. Only adjudicated records get
   "annotation_status":"adjudicated". Save as data/benchmarks/phase8/pilot_adjudicated.jsonl.
   Do not simply relabel the draft key as adjudicated. Revise/reject ambiguous or miscategorized claims
   before finalizing the pilot. If a claim requires multiple passages jointly, revise it for this particular
   pilot or flag it for a separate multi-evidence experiment; never force an individual entailment label.
   Keep the final pilot and its variants outside the final held-out benchmark; use its results for diagnosis only.

## Run after annotation
python diagnose_phase8.py --mode all --references data/benchmarks/phase8/pilot_adjudicated.jsonl --out data/results/phase8/pilot_adjudicated_results.json

Optional --mode retrieval, nli, full, all. Each mode can use its own output filename.
The runner refuses to overwrite results. Use a fresh output filename for repeat runs.
It uses the existing Retriever, NLI and decide functions, not a reimplementation of these algorithms.
It does not instantiate spaCy, write the POC audit databases or modify the index.
Selected-pair scoring is separate from full Top-5 inference and is not fed into its decisions.
Reported pair argmax accuracy is different from thresholded claim classification accuracy.
Recall@5 is mean fraction of annotated relevant passage IDs retrieved for claims with nonempty reference sets;
hit@5 is mean indicator of at least one hit. I claims are excluded from this denominator.
Evidence-set membership is a diagnostic, not proof that the attribution is correct; incomplete annotations can miss alternatives.
Macro-F1 averages the three label F1s (undefined F1 treated as zero); avoid interpreting subset metrics when classes are missing.
False Acceptance Rate denominator is the number of C/I reference claims.
Latency excludes model loading, extraction, selected evidence scoring and audit I/O; one pass is not a timing benchmark.
A human should inspect each incorrect verdict; the runner does not assign causal error categories automatically.

The provided pilot claims are diagnostic, not the formal 200-claim dataset. Draft category membership, evidence relevance,
out-of-scope status and wording require human confirmation. Out-of-scope product-specific assertions are not validated
against external manuals and must not be treated as true just because they sound plausible. The textbook is the only
reference for this evaluation. The row-level trigger claim is deliberately retained from earlier diagnostics.

Local checks performed during package creation: syntax, schema/reference ID validation,
saved-score replay using Phase 6 decide with controlled stand-ins, synthetic metric checks.
The real pretrained model run and full Windows integration remain to be tested on your machine.
