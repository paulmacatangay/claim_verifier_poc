"""Layout adapter for the exact supplied Chapter 5 PDF (printed pp. 183–238).

Coordinates are specific to the SHA-256 below. No external knowledge or
researcher-written explanations are inserted. Other PDFs use the generic reader.
Figures and notes remain separate evidence, not interleaved with main prose.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

SOURCE_SHA256 = "451cbba555cdf28b24b4ca4438ed25226a69a44c3de6e2feee54cbe0a9191217"
CHAPTER = "Chapter 5 Advanced SQL"
# (printed page, vertical bounds in PDF points, parent section, item label).
# Each range encloses the complete floating item, including its caption.
FLOATS = [
    (185, 230, 620, "5.1.1 JDBC", "Figure 5.1"),
    (189, 80, 228, "5.1.1.5 Prepared Statements", "Figure 5.2"),
    (192, 80, 240, "5.1.1.7 Metadata Features", "Figure 5.3"),
    (194, 80, 361, "5.1.2 Database Access from Python", "Figure 5.4"),
    (195, 85, 535, "5.1.3 ODBC", "Figure 5.5"),
    (198, 80, 291, "5.1.4 Embedded SQL", "Note 5.1"),
    (199, 80, 237, "5.2.1 Declaring and Invoking SQL Functions and Procedures", "Figure 5.6"),
    (200, 80, 250, "5.2.1 Declaring and Invoking SQL Functions and Procedures", "Figure 5.7"),
    (203, 80, 535, "5.2.2 Language Constructs for Procedures and Functions", "Figure 5.8"),
    (204, 80, 509, "5.2 Functions and Procedures", "Note 5.2"),
    (207, 83, 408, "5.3.2 Triggers in SQL", "Figure 5.9"),
    (209, 83, 304, "5.3.2 Triggers in SQL", "Figure 5.10"),
    (209, 490, 620, "5.3.2 Triggers in SQL", "Figure 5.11"),
    (211, 83, 318, "5.3.2 Triggers in SQL", "Figure 5.12"),
    (212, 80, 460, "5.3.2 Triggers in SQL", "Note 5.3"),
    (213, 70, 209, "5.4 Recursive Queries", "Figure 5.13"),
    (215, 60, 614, "5.4.1 Transitive Closure Using Iteration", "Figure 5.14"),
    (216, 68, 194, "5.4.1 Transitive Closure Using Iteration", "Figure 5.15"),
    (217, 80, 250, "5.4.2 Recursion in SQL", "Figure 5.16"),
    (222, 80, 610, "5.5.1 Ranking", "Note 5.4"),
    (225, 68, 582, "5.5.3 Pivoting", "Figure 5.17"),
    (226, 68, 271, "5.5.3 Pivoting", "Figure 5.18"),
    (229, 68, 336, "5.5.4 Rollup and Cube", "Figure 5.19"),
    (233, 80, 492, "Practice Exercises", "Figure 5.20"),
    (234, 83, 201, "Practice Exercises", "Figure 5.21"),
    (237, 68, 194, "Exercises", "Figure 5.22"),
]
# Footnote region starts. Keep all extracted footnote text as separate evidence.
FOOTNOTES = {186:579, 187:622, 199:603, 212:611, 213:598, 217:598,
             218:598, 219:588, 220:598, 221:608, 223:579, 226:610, 229:575}
BACK_MATTER = {"Review Terms", "Practice Exercises", "Exercises", "Tools", "Further Reading", "Credits"}
HEADING = re.compile(r"^5(?:\.\d+)+\n[^\n]+$")
# Actual line-break compounds in this PDF whose hyphen is lexical, not discretionary.
KEEP_HYPHEN = {("3", "day"), ("general", "purpose"), ("host", "language"),
               ("large", "scale"), ("product", "specific"), ("user", "entered")}


def _clean(text: str, normalize: bool) -> str:
    if normalize:
        text = unicodedata.normalize("NFKC", text)
    def rejoin(m):
        a, b = m.groups()
        return a + ("-" if (a.lower(), b.lower()) in KEEP_HYPHEN else "") + b
    text = re.sub(r"(\w+)-\s*\n\s*([a-z]+)", rejoin, text)
    return " ".join(text.split())


def read_chapter5_layout(path: str | Path, cfg):
    # Local import avoids a circular import during module loading.
    from .textbook import Block, _open_pdf, file_sha256
    if file_sha256(path) != SOURCE_SHA256:
        raise ValueError("Chapter 5 layout profile requires the exact reviewed PDF")
    if cfg.first_pdf_page != 1 or cfg.page_offset != 182:
        raise ValueError("For the reviewed 56-page PDF use first_pdf_page=1, page_offset=182")
    main, ancillary = [], []
    section = "Introduction"
    with _open_pdf(Path(path)) as doc:
        if len(doc) != 56:
            raise ValueError("Reviewed Chapter 5 PDF must contain 56 pages")
        for i, page in enumerate(doc):
            printed = i + 183
            regions = [r for r in FLOATS if r[0] == printed]
            collected = {r: [] for r in regions}
            foot = []
            body = []
            def flush():
                if body:
                    flat = _clean("\n".join(body), cfg.normalize_unicode)
                    if flat:
                        main.append(Block(flat, printed, CHAPTER, section))
                    body.clear()
            for b in page.get_text("blocks"):
                if b[6] != 0:
                    continue
                x0, y0, x1, y1, text = b[:5]
                text = text.strip()
                if not text:
                    continue
                # Running headers are a fixed top-margin region in this edition.
                if y1 <= 50 or (printed == 183 and (y1 < 200 or y0 > 625)):
                    continue
                matched = [r for r in regions if y0 >= r[1] and y1 <= r[2]]
                if matched:
                    collected[matched[0]].append(text)
                    continue
                if printed in FOOTNOTES and y0 >= FOOTNOTES[printed]:
                    foot.append(text)
                    continue
                if (printed <= 231 and HEADING.fullmatch(text)) or text in BACK_MATTER:
                    flush()
                    section = " ".join(text.split())
                    continue
                body.append(text)
            flush()
            for r, parts in collected.items():
                if not parts:
                    raise ValueError(f"Layout item {r[4]} on page {printed} was not extracted")
                # Keep source token sequence; PDF table/SQL text is not a reconstructed table.
                ancillary.append(Block(_clean("\n".join(parts), cfg.normalize_unicode),
                                       printed, CHAPTER, f"{r[3]} | {r[4]}"))
            if foot:
                ancillary.append(Block(_clean("\n".join(foot), cfg.normalize_unicode),
                                       printed, CHAPTER, f"{section} | Footnotes"))
        return main, ancillary, {"pages_read": len(doc), "outline_entries": len(doc.get_toc())}
