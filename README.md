# Claim verification proof of concept

Working prototype for the thesis *An Evidence-Grounded Verification Pipeline for AI-Generated Academic Content Using Claim-Level Natural Language Inference*.

It takes AI-generated text, splits it into claims, finds the closest passages in **one textbook only**, and labels each claim **Supported**, **Contradicted** or **Insufficient Evidence**. It shows the passage with chapter, section and page, flags everything except Supported for instructor review, and writes two audit logs. It never rewrites or corrects the text.

## What is and is not verified in this build

| Part | Status |
|---|---|
| Passage segmentation, retrieval fusion, decision rule (Eq. 3.11), claim extraction, two audit logs, CLI, Streamlit page | Written and covered by 105 automated tests, all run on the **stub** backend |
| Chapter limit (`only_chapters`), section exclusion (`exclude_sections`), ligature clean-up (`normalize_unicode`) and the `check` command | Written and tested on the sample book and on a small generated PDF whose bookmarks nest chapters under parts. The `check` command's real-model steps are tested only with stand-in models, so run it on your computer to see the real result |
| `real` backend (all-MiniLM-L6-v2 and cross-encoder/nli-deberta-v3-base) | Written, **not run** where this was built, because the workspace could not reach Hugging Face. Run the first-use check below before trusting it |
| `alpha` (fusion weight) and the two NLI thresholds | **Placeholders** (0.5, 0.80, 0.80). The page warns until `"tuned": true` is set after validation selects them |
| Labels from the stub backend | Wiring checks only. Never report them |

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm                # or en_core_web_md, see Limitations
```

Run every command from this folder, with `python -m verifier`.

### Try it without the textbook or any model download (stub)

```bash
python -m verifier build-index --config config.stub.json --textbook samples/mini_textbook.txt
VERIFIER_CONFIG=config.stub.json streamlit run app.py      # Windows PowerShell: $env:VERIFIER_CONFIG="config.stub.json"
python -m verifier verify --config config.stub.json --file samples/sample_ai_text.txt
```

The page shows a red STUB MODE banner for as long as this configuration is in use.

### Real run

1. Put your licensed copy of *Database System Concepts*, 7th edition, in a folder that is **not** tracked by git (the textbook, `data/` and `config.json` are already in `.gitignore`).
2. `cp config.example.json config.json` (Windows: `copy`), then set `first_pdf_page` and `page_offset` so that printed page numbers match the book (printed page = PDF page + `page_offset`), and set `"only_chapters": [5]` so that only Chapter 5 (Advanced SQL) is indexed. Leave it as `[]` to index the whole file. If the build stops with a list of labels that shows only Chapter 1 and the Parts, the PDF's bookmarks nest the other chapters one level down: set `"toc_chapter_level": 2` and `"toc_section_level": 3`. To leave out question and reference sections, add `"exclude_sections": ["Exercises", "Further Reading"]`; the build prints every section it found, so you can choose the words. Do this only if the group agrees, because it changes what counts as the textbook. Rebuild the index after any of these changes (the `check` command warns when the index and the config disagree).
3. Build the index. It prints the number of passages per chapter and the share inside 100 to 150 words. Compare the chapter table with the printed contents page before going further.
   ```bash
   python -m verifier build-index --config config.json --textbook path/to/textbook.pdf
   ```
4. Run the setup check: `python -m verifier check --config config.json`. The first run downloads both models (several hundred MB) from Hugging Face, so keep the internet on. Fix every `FAIL` and read every `WARN`.
5. Start the page: `streamlit run app.py`, or try the command line: `python -m verifier verify --config config.json --file samples/sample_ai_text.txt`.

**First-use check for the real backend** (this could not be done where the POC was built). Before indexing the full book, try the real models on the small sample book. Copy `config.example.json` to `config.mini.json`, set `index_dir` to `data/index_mini` and `log_dir` to `data/logs_mini`, then:

```bash
python -m verifier build-index --config config.mini.json --textbook samples/mini_textbook.txt
python -m verifier verify --config config.mini.json --file samples/sample_ai_text.txt
```

Then run `python -m verifier check --config config.mini.json`; it loads both models and reads three test pairs with the NLI model. Check that the labels are not all the same, that the sentence about isolation in the sample text retrieves the isolation passage at rank 1 or 2, and that per-claim latency is plausible. An index built with the stub encoder is refused by the real backend (and the reverse), with a message telling you to rebuild.

## Commands

| Command | Purpose |
|---|---|
| `build-index --textbook FILE [--out DIR] [--only-chapters N ...] [--exclude-sections WORD ...]` | Segment the textbook (PDF, or .txt with form feeds between pages), optionally keep only some chapters and leave out some sections, and embed the passages. Prints passages per chapter and per section |
| `check` | Check Python, libraries, the spaCy model, both pretrained models (real backend) and the index. Writes no log |
| `verify --file FILE` or `--text "..."` (`--json` for machine output) | One verification run |
| `show-log [--run-id ID]` | List runs, or show one run with its evidence |
| `purge-logs --days N` | Delete runs older than N days from both logs |

## Configuration

All settings are in one JSON file (`Config` in `verifier/config.py`); unknown keys are rejected. The page does not let users change them, so every run is reproducible from the logged configuration.

| Key | Default | Note |
|---|---|---|
| `passage_min_words`, `passage_max_words` | 100, 150 | Passage length target |
| `exclude_sections` | `[]` | Words from section titles to leave out when building the index, for example `["Exercises", "Further Reading"]`. Case-insensitive, matched against the title without its number. Needs PDF bookmarks that carry the section titles |
| `normalize_unicode` | `true` | Turns PDF ligature glyphs (fi, ff, fl, ffi, ffl) into plain letters before segmentation, so keyword search and the models see ordinary words |
| `only_chapters` | `[]` | Chapter numbers to keep when building the index, for example `[5]`. Empty means the whole file. If a PDF's bookmarks are missing, chapters are read from "Chapter N" headings, and the build stops with a list of the labels it found if none match |
| `top_k` | 5 | Passages per claim |
| `alpha` | 0.5 | **Placeholder.** F = alpha x BM25 + (1 - alpha) x dense, each min-max normalised per claim |
| `bm25_k1`, `bm25_b`, `bm25_epsilon` | 1.5, 0.75, 0.25 | `rank_bm25` 0.2.2 BM25Okapi defaults |
| `tau_entail`, `tau_contra` | 0.80, 0.80 | **Placeholders.** Eq. 3.11 thresholds |
| `dense_model`, `nli_model` | all-MiniLM-L6-v2, nli-deberta-v3-base | Used as published, without fine-tuning |
| `spacy_model` | en_core_web_sm | Claim extraction |
| `backend` | `real` | `stub` for wiring tests only |
| `tuned` | false | Set to true only after validation selects `alpha` and the thresholds |

## Decision rule (Eq. 3.11)

E and C are the highest entailment and contradiction probabilities over the five retrieved passages.
Supported if E >= tau_E and E > C. Contradicted if C >= tau_C and C > E. Otherwise Insufficient Evidence.
Insufficient Evidence means the textbook does not settle the claim; it does not mean the claim is false.

## Audit logs (Table 3.8)

Two SQLite files in `data/logs/`, kept separate on purpose and joined only by `verification_run_id` and `claim_id`:

- `content_examination.sqlite` holds the submitted text (once per run, in `runs`) and one row per claim in `claims`: extracted claim, predicted label, review flag, latency, pipeline version.
- `source_evidence.sqlite` holds one row per retrieved passage: textbook and edition, passage ID, chapter, section, pages, rank, BM25, dense and fused scores, the three NLI probabilities, evidence status and reason. It stores **no textbook text**; the passage text is looked up from the index by passage ID.

The submitted text is stored in the log, so treat `data/` as confidential and set a retention period with `purge-logs`. Files are created with owner-only permissions where the operating system supports it.

## Reuse in the experiments

`VerificationPipeline`, `Retriever`, `decide` and `ClaimExtractor` are importable, so the benchmark scripts can run the same code path as the page. `verify` records per-claim latency (retrieval, NLI and decision; extraction time is reported separately per run). Record the hardware, Python and library versions next to any latency you report; the configuration hash is already in `pipeline_version`.

## Limitations

- **Claim extraction uses a small English parser and rules.** It splits only clear "and" / "but" coordination and semicolons, and it keeps negation intact. It will miss some compound claims and mis-tag some domain words (for example it mislabels "refers" and "guarantees" as nouns in a few test sentences). Those claims are kept and carry a visible parser warning rather than being dropped. `en_core_web_md` handled the foreign-key test sentence that `en_core_web_sm` mis-parsed; compare models on the annotated claims in Experiment A before choosing one.
- **Pronouns.** A pronoun in the same sentence is resolved to that sentence's subject. A pronoun that starts a sentence is resolved to the previous sentence's subject, which can be wrong ("A relation has a primary key. It must be unique." becomes a claim about the relation), so those claims carry a confirm-the-reference warning. Pronouns that cannot be resolved are left as written and warned.
- **One textbook, one edition.** A claim that is true in general but not in this book is Insufficient Evidence.
- **Retrieval is the ceiling.** If the right passage is not in the top five, the label cannot be Supported or Contradicted. Measure retrieval recall separately (Experiment A).
- **Section exclusion works on whole pages.** A page is labelled with the last section that starts on or before it, so a page where an excluded section starts is left out completely, including the end of the section before it.
- **No rewriting, no correction.** The tool reports and flags only.

## Tests

```bash
python -m pytest -q
```

Covers the Eq. 3.11 truth table, the chapter limit, section exclusion, ligature clean-up, the setup check (with stand-in models), passage segmentation, retrieval fusion and tie-breaking, claim extraction cases, log separation (no passage text and no submitted text in the evidence log), the run-to-run join, an end-to-end CLI run, and the Streamlit page driven headlessly.

## Corrected Original Pipeline - Baseline Status

This branch contains the corrected proof-of-concept implementation of
claim-level verification for AI-generated database management
instructional content.

The original architecture is retained:

- spaCy-based claim extraction with manual-review safeguards.
- BM25 and all-MiniLM-L6-v2 hybrid retrieval.
- Fixed Top-5 evidence selection.
- DeBERTa-based Natural Language Inference.
- Independent maximum entailment and contradiction aggregation.
- Supported, Contradicted, and Insufficient Evidence classifications.
- Inference conflict detection and evidence attribution.
- Content Examination and Source Evidence audit logs.

The corrected Chapter 5 configuration is provided in config.phase4.json.
Licensed textbook files, generated indices, embeddings, research
datasets, and audit databases are excluded from the repository.

The current configuration retains an untuned fusion weight of 0.50
and entailment and contradiction thresholds of 0.80.

Software validation recorded 126 passing tests and one skipped test.
Phases 8 and 9 completed preliminary diagnostic evaluations.
Formal parameter tuning and held-out evaluation remain pending.

Known limitations include conservative claim extraction, contextual
reference resolution, SQL code segmentation, technical entailment
recognition, and sensitivity to high contradiction scores.

This branch serves as the corrected original baseline before formal
evaluation and subsequent algorithmic improvements.

