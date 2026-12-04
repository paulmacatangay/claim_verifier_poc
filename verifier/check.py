"""One-command setup check: ``python -m verifier check``.

It answers, in order: is Python new enough, are the libraries installed, does the spaCy
model load, do the two pretrained models load and behave sensibly (real backend only),
and is there an index that matches the current settings.

It does not verify any text and it writes no audit log. A WARN means "look at this";
a FAIL means the system will not run until it is fixed.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

from .config import Config
from .nli import make_nli
from .retrieve import make_encoder

OK, WARN, FAIL = "OK", "WARN", "FAIL"


@dataclass
class Check:
    name: str
    status: str
    detail: str


# Three pairs with an answer any NLI model should get right. They only show that the
# model loaded and reads premise and claim in the right order; they are not a test of quality.
_PREMISE = (
    "In SQL, the group by clause groups together the rows that have the same values in the "
    "listed attributes, and aggregate functions are then applied to each group."
)
_SMOKE_PAIRS = (
    ("a claim the passage supports", "The group by clause groups rows that have the same values.", "entailment"),
    ("a claim the passage contradicts", "The group by clause does not group rows that have the same values.", "contradiction"),
    ("a claim the passage does not cover", "A B-tree index stores its keys in sorted order.", "neutral"),
)


def _version(pip_name: str) -> str:
    try:
        return metadata.version(pip_name)
    except metadata.PackageNotFoundError:
        return "installed"


def _library_checks(cfg: Config) -> list[Check]:
    # (import name, pip name, needed only for the real backend)
    wanted = [
        ("numpy", "numpy", False),
        ("rank_bm25", "rank-bm25", False),
        ("spacy", "spacy", False),
        ("pandas", "pandas", False),
        ("streamlit", "streamlit", False),
        ("pymupdf", "PyMuPDF", False),
        ("torch", "torch", True),
        ("transformers", "transformers", True),
        ("sentence_transformers", "sentence-transformers", True),
    ]
    results: list[Check] = []
    for module, pip_name, real_only in wanted:
        if real_only and cfg.backend != "real":
            continue
        found = importlib.util.find_spec(module) is not None
        if not found and module == "pymupdf":
            found = importlib.util.find_spec("fitz") is not None  # older PyMuPDF
        if found:
            results.append(Check(f"library {pip_name}", OK, _version(pip_name)))
        else:
            results.append(Check(f"library {pip_name}", FAIL, f"not installed: pip install {pip_name}"))
    return results


def _spacy_check(cfg: Config) -> Check:
    if importlib.util.find_spec("spacy") is None:
        return Check(f"spaCy model {cfg.spacy_model}", FAIL, "spaCy is not installed")
    import spacy

    try:
        spacy.load(cfg.spacy_model)
    except OSError:
        return Check(f"spaCy model {cfg.spacy_model}", FAIL, f"not installed: python -m spacy download {cfg.spacy_model}")
    return Check(f"spaCy model {cfg.spacy_model}", OK, "loads")


def _model_checks(cfg: Config) -> list[Check]:
    """Load both pretrained models and run a few pairs. The first run downloads them."""
    results: list[Check] = []

    started = time.perf_counter()
    try:
        encoder = make_encoder(cfg)
        vectors = encoder.encode(["A relation is in third normal form."])
    except Exception as exc:  # noqa: BLE001 - report any failure to the user
        results.append(Check(f"dense model {cfg.dense_model}", FAIL, f"{type(exc).__name__}: {exc}"))
    else:
        seconds = time.perf_counter() - started
        results.append(
            Check(f"dense model {cfg.dense_model}", OK, f"{vectors.shape[1]}-dimension vectors, loaded and ran in {seconds:.1f} s")
        )

    started = time.perf_counter()
    try:
        nli = make_nli(cfg)
        verdicts: list[str] = []
        problems: list[str] = []
        for description, claim, expected in _SMOKE_PAIRS:
            s = nli.score([_PREMISE], claim)[0]
            probabilities = {"entailment": s.entailment, "contradiction": s.contradiction, "neutral": s.neutral}
            top = max(probabilities, key=probabilities.get)
            verdicts.append(f"{expected[:5]}={probabilities[expected]:.2f}")
            if top != expected:
                problems.append(f"{description}: expected {expected}, model says {top} ({probabilities[top]:.2f})")
    except Exception as exc:  # noqa: BLE001
        results.append(Check(f"NLI model {cfg.nli_model}", FAIL, f"{type(exc).__name__}: {exc}"))
    else:
        seconds = time.perf_counter() - started
        device = getattr(nli, "_device", "unknown device")
        if problems:
            results.append(Check(f"NLI model {cfg.nli_model}", WARN, "loaded, but " + "; ".join(problems)))
        else:
            results.append(
                Check(f"NLI model {cfg.nli_model}", OK, f"three test pairs read correctly ({', '.join(verdicts)}); {device}; {seconds:.1f} s")
            )
    return results


def _index_checks(cfg: Config, base_dir: str | Path) -> list[Check]:
    index_dir = Path(base_dir) / cfg.index_dir
    results: list[Check] = []
    needed = ("passages.jsonl", "embeddings.npy", "manifest.json")
    missing = [name for name in needed if not (index_dir / name).exists()]
    if missing:
        results.append(
            Check("index", FAIL, f"missing {', '.join(missing)} in {index_dir}. Build it: python -m verifier build-index --config <config> --textbook <file>")
        )
        return results

    manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
    stats = manifest.get("length_stats", {})
    chapters = manifest.get("chapters", [])
    n_passages = stats.get("passages", 0)
    results.append(
        Check(
            "index",
            OK,
            f"{n_passages} passages from {manifest.get('source_file', '?')} in {len(chapters)} chapter label(s); "
            f"{stats.get('share_within_target', 0):.0%} within {cfg.passage_min_words}-{cfg.passage_max_words} words",
        )
    )

    built_with = manifest.get("encoder")
    expected = "stub-hashing" if cfg.backend == "stub" else cfg.dense_model
    if built_with and not str(built_with).startswith(expected):
        results.append(
            Check("index matches backend", FAIL, f"built with {built_with!r} but the current backend needs {expected!r}: rebuild the index")
        )
    else:
        results.append(Check("index matches backend", OK, str(built_with)))

    built_limit = manifest.get("segmentation", {}).get("only_chapters", [])
    if sorted(built_limit) != sorted(cfg.only_chapters):
        results.append(
            Check("chapter limit", WARN, f"index was built with only_chapters={built_limit}, config now says {cfg.only_chapters}: rebuild if you changed it on purpose")
        )
    elif cfg.only_chapters:
        results.append(Check("chapter limit", OK, f"only chapter(s) {cfg.only_chapters}"))
    elif len(chapters) > 1 and n_passages >= 30:
        results.append(
            Check("chapter limit", WARN, f"no limit: the index covers {len(chapters)} chapters. The study scope is Chapter 5, so set only_chapters to [5] and rebuild")
        )

    seg = manifest.get("segmentation", {})
    built_excl = sorted(w.lower() for w in seg.get("exclude_sections", []))
    now_excl = sorted(w.lower() for w in cfg.exclude_sections)
    if built_excl != now_excl:
        results.append(
            Check("section exclusion", WARN, f"index was built with exclude_sections={seg.get('exclude_sections', [])}, config now says {cfg.exclude_sections}: rebuild if you changed it on purpose")
        )
    elif cfg.exclude_sections:
        results.append(Check("section exclusion", OK, f"left out sections with: {', '.join(cfg.exclude_sections)}"))
    if seg.get("normalize_unicode", False) != cfg.normalize_unicode:
        results.append(
            Check("unicode normalisation", WARN, f"index was built with it {'on' if seg.get('normalize_unicode', False) else 'off'}, config now says {'on' if cfg.normalize_unicode else 'off'}: rebuild the index")
        )

    if n_passages < 30:
        results.append(
            Check("textbook size", WARN, f"only {n_passages} passages: this looks like the small sample book, not the real textbook")
        )
    return results


def run_checks(cfg: Config, base_dir: str | Path = ".") -> list[Check]:
    results: list[Check] = []
    ok_python = sys.version_info >= (3, 10)
    results.append(Check("python", OK if ok_python else FAIL, sys.version.split()[0] + ("" if ok_python else " (need 3.10 or newer)")))
    results.extend(_library_checks(cfg))
    results.append(_spacy_check(cfg))
    if cfg.backend == "stub":
        results.append(Check("backend", WARN, "stub: labels only test the wiring and are never results. Use backend \"real\" for testing"))
    else:
        results.append(Check("backend", OK, "real"))
        results.extend(_model_checks(cfg))
    results.extend(_index_checks(cfg, base_dir))
    if not cfg.tuned:
        results.append(Check("settings", WARN, f"alpha={cfg.alpha}, tau_entail={cfg.tau_entail}, tau_contra={cfg.tau_contra} are placeholders until tuned on validation data"))
    return results


def format_checks(results: list[Check]) -> str:
    lines = [f"[{r.status:<4}] {r.name}: {r.detail}" for r in results]
    counts = {s: sum(r.status == s for r in results) for s in (OK, WARN, FAIL)}
    lines.append("")
    lines.append(f"{counts[OK]} OK, {counts[WARN]} to look at, {counts[FAIL]} to fix")
    return "\n".join(lines)
