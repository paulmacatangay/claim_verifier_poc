import pytest

from verifier.config import Config
from verifier.textbook import (
    Passage,
    Block,
    build_passages,
    chapter_number,
    chapter_summary,
    clean_pages,
    exclude_sections,
    length_stats,
    load_passages,
    save_passages,
    section_summary,
    section_title,
    split_sentences,
)

from conftest import MINI_TEXTBOOK


def test_split_sentences_keeps_abbreviations_together():
    text = "Keys, e.g. a primary key, identify tuples. Fig. 2 shows this. A new sentence follows."
    assert split_sentences(text) == [
        "Keys, e.g. a primary key, identify tuples.",
        "Fig. 2 shows this.",
        "A new sentence follows.",
    ]


def test_clean_pages_removes_page_numbers_and_repeated_headers_and_rejoins_hyphens():
    pages = [
        (1, "Database System Concepts\nThe body has a hyphen-\nated word.\n1"),
        (2, "Database System Concepts\nMore body text here.\n2"),
        (3, "Database System Concepts\nEven more body text.\n3"),
    ]
    cleaned = dict(clean_pages(pages))
    assert "hyphenated" in cleaned[1]
    assert not cleaned[1].rstrip().endswith("1")


def test_passages_follow_the_target_length_and_carry_locators():
    passages, info = build_passages(MINI_TEXTBOOK, Config(backend="stub"))
    assert len(passages) >= 3
    ids = [p.passage_id for p in passages]
    assert len(ids) == len(set(ids)), "passage ids must be unique"
    cfg = Config()
    for p in passages:
        assert p.chapter, "every passage needs a chapter"
        assert p.section, "every passage needs a section"
        assert p.page_start >= 1 and p.page_end >= p.page_start
        assert p.word_count == len(p.text.split())
        assert p.word_count <= cfg.passage_max_words
    stats = length_stats(passages, cfg)
    assert stats["passages"] == len(passages)
    assert info["labeling_mode"] in {"headings", "outline"}


def test_a_passage_never_mixes_chapters():
    passages, _ = build_passages(MINI_TEXTBOOK, Config(backend="stub"))
    chapters = [row["chapter"] for row in chapter_summary(passages)]
    assert len(chapters) == len(set(chapters)) >= 3
    # passages come out in book order, so chapters appear as consecutive runs
    seen, last = [], None
    for p in passages:
        if p.chapter != last:
            seen.append(p.chapter)
            last = p.chapter
    assert len(seen) == len(set(seen))


def test_locator_format():
    one = Passage("p1", "text", "Chapter 1 A", "1.1 B", 4, 4, 1)
    two = Passage("p2", "text", "Chapter 1 A", None, 4, 5, 1)
    assert one.locator() == "Chapter 1 A; 1.1 B; p. 4"
    assert two.locator() == "Chapter 1 A; pp. 4-5"


def test_passages_round_trip(tmp_path):
    passages, _ = build_passages(MINI_TEXTBOOK, Config(backend="stub"))
    save_passages(passages, tmp_path / "p.jsonl")
    assert load_passages(tmp_path / "p.jsonl") == passages


# ---------------------------------------------------------------------------
# chapter limit (only_chapters)
# ---------------------------------------------------------------------------
def test_chapter_number_reads_common_label_styles():
    assert chapter_number("Chapter 5 Advanced SQL") == 5
    assert chapter_number("CHAPTER 12: Physical Storage") == 12
    assert chapter_number("5 Advanced SQL") == 5
    assert chapter_number("5. Advanced SQL") == 5
    assert chapter_number("Preface") is None
    assert chapter_number("") is None
    assert chapter_number(None) is None


def test_only_chapters_keeps_just_the_chosen_chapter():
    passages, info = build_passages(MINI_TEXTBOOK, Config(backend="stub", only_chapters=[2]))
    assert passages and {chapter_number(p.chapter) for p in passages} == {2}
    assert info["only_chapters"] == [2]
    assert info["excluded_blocks"] > 0


def test_limited_passages_match_the_same_chapter_in_the_full_build():
    full, _ = build_passages(MINI_TEXTBOOK, Config(backend="stub"))
    limited, _ = build_passages(MINI_TEXTBOOK, Config(backend="stub", only_chapters=[2]))
    assert [p.text for p in limited] == [p.text for p in full if chapter_number(p.chapter) == 2]
    assert limited[0].passage_id == "P-00001", "ids restart inside the limited index"


def test_only_chapters_can_keep_more_than_one_chapter():
    passages, _ = build_passages(MINI_TEXTBOOK, Config(backend="stub", only_chapters=[1, 3]))
    assert {chapter_number(p.chapter) for p in passages} == {1, 3}


def test_empty_only_chapters_keeps_everything():
    everything, info = build_passages(MINI_TEXTBOOK, Config(backend="stub", only_chapters=[]))
    assert len({chapter_number(p.chapter) for p in everything}) >= 3
    assert info["excluded_blocks"] == 0


def test_a_chapter_that_is_not_there_lists_the_labels_that_were_found():
    with pytest.raises(ValueError, match="Chapter labels the reader found") as excinfo:
        build_passages(MINI_TEXTBOOK, Config(backend="stub", only_chapters=[99]))
    assert "Chapter 1" in str(excinfo.value)


def test_config_rejects_bad_only_chapters():
    for bad in ([0], [-1], ["5"], [True], "5", 5):
        with pytest.raises(ValueError):
            Config(only_chapters=bad)
    assert Config(only_chapters=[5]).only_chapters == [5]


def test_only_chapters_is_stored_in_the_manifest(tmp_path):
    import json
    from conftest import build_stub_index
    from dataclasses import replace

    cfg = replace(Config(backend="stub"), only_chapters=[2], index_dir=str(tmp_path / "index"))
    from verifier.retrieve import make_encoder
    from verifier.textbook import build_manifest

    passages, info = build_passages(MINI_TEXTBOOK, cfg)
    manifest = build_manifest(MINI_TEXTBOOK, cfg, passages, info, make_encoder(cfg).name)
    assert manifest["segmentation"]["only_chapters"] == [2]
    assert [row["chapter"] for row in manifest["chapters"]] and all(
        chapter_number(row["chapter"]) == 2 for row in manifest["chapters"]
    )


# ---------------------------------------------------------------------------
# ligatures (Unicode normalisation)
# ---------------------------------------------------------------------------
def test_clean_pages_turns_pdf_ligatures_into_plain_letters_and_rejoins_split_words():
    pages = [(1, "Speci\ufb01cally, systems di\ufb00er. The o\ufb03ce is o\ufb00.\nThe syntax is de-\n\ufb01ned by the standard.")]
    text = dict(clean_pages(pages))[1]
    for word in ("Specifically", "differ", "office", "off."):
        assert word in text
    assert "defined by the standard" in text
    assert not any(ch in text for ch in "\ufb00\ufb01\ufb02\ufb03\ufb04")


def test_unicode_normalisation_can_be_switched_off():
    pages = [(1, "Speci\ufb01cally this stays as written.")]
    assert "\ufb01" in dict(clean_pages(pages, normalize=False))[1]


def test_build_passages_records_normalisation_in_info_and_manifest():
    from verifier.retrieve import make_encoder
    from verifier.textbook import build_manifest

    cfg = Config(backend="stub")
    passages, info = build_passages(MINI_TEXTBOOK, cfg)
    assert info["normalize_unicode"] is True
    manifest = build_manifest(MINI_TEXTBOOK, cfg, passages, info, make_encoder(cfg).name)
    assert manifest["segmentation"]["normalize_unicode"] is True


# ---------------------------------------------------------------------------
# leaving sections out (exclude_sections)
# ---------------------------------------------------------------------------
def test_section_title_drops_the_number():
    assert section_title("5.6 Summary") == "Summary"
    assert section_title("Exercises") == "Exercises"
    assert section_title("5.1.2 Prepared Statements") == "Prepared Statements"
    assert section_title(None) == ""


def test_exclude_sections_leaves_out_matching_sections_ignoring_case_and_numbers():
    passages, info = build_passages(MINI_TEXTBOOK, Config(backend="stub", exclude_sections=["acid"]))
    assert passages and all("acid" not in section_title(p.section).lower() for p in passages)
    assert info["excluded_by_section"] > 0
    assert any("ACID" in label for label in info["excluded_section_labels"])


def test_exclude_sections_works_together_with_only_chapters():
    passages, _ = build_passages(MINI_TEXTBOOK, Config(backend="stub", only_chapters=[3], exclude_sections=["Concurrency"]))
    titles = {section_title(p.section) for p in passages}
    assert {chapter_number(p.chapter) for p in passages} == {3}
    assert titles and not any("Concurrency" in t for t in titles)
    assert any("ACID" in t for t in titles)


def test_exclude_sections_that_match_nothing_change_nothing():
    full, _ = build_passages(MINI_TEXTBOOK, Config(backend="stub"))
    same, info = build_passages(MINI_TEXTBOOK, Config(backend="stub", exclude_sections=["zzz"]))
    assert [p.text for p in same] == [p.text for p in full]
    assert info["excluded_by_section"] == 0 and info["excluded_section_labels"] == []


def test_excluding_every_section_is_an_error():
    blocks = [Block("some text", 1, "Chapter 1 X", "1.1 Exercises")]
    with pytest.raises(ValueError, match="left out"):
        exclude_sections(blocks, ["exercises"])


def test_section_summary_counts_passages_per_section():
    passages, _ = build_passages(MINI_TEXTBOOK, Config(backend="stub"))
    rows = section_summary(passages)
    assert sum(r["passages"] for r in rows) == len(passages)
    assert all(r["section"] for r in rows)


def test_config_rejects_bad_exclude_sections_and_normalisation_flag():
    for bad in ([""], [" "], [5], "Exercises"):
        with pytest.raises(ValueError):
            Config(exclude_sections=bad)
    with pytest.raises(ValueError):
        Config(normalize_unicode="yes")
    assert Config(exclude_sections=["Exercises", "Further Reading"]).exclude_sections == ["Exercises", "Further Reading"]


# ---------------------------------------------------------------------------
# a PDF whose bookmarks nest chapters under parts, like the real textbook
# ---------------------------------------------------------------------------
def _make_nested_pdf(path):
    try:
        import pymupdf as fitz
    except ImportError:
        fitz = pytest.importorskip("fitz")
    words = ("A transaction groups several operations into one unit of work that is either committed or rolled back. "
             "The database system keeps a log so that it can restore a consistent state after a failure. ") * 2
    doc = fitz.open()
    for page_no in range(1, 7):
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(40, 40, 550, 800), f"Page {page_no}. " + words, fontsize=9)
    doc.set_toc([
        [1, "PART ONE RELATIONAL LANGUAGES", 1],
        [2, "Chapter 4 Intermediate SQL", 1],
        [2, "Chapter 5 Advanced SQL", 2],
        [3, "5.1 Accessing SQL", 2],
        [3, "5.6 Summary", 3],
        [3, "Exercises", 4],
        [3, "Further Reading", 5],
        [2, "Chapter 6 Database Design", 6],
    ])
    doc.save(str(path))
    doc.close()


def test_pdf_with_chapters_nested_under_parts_needs_the_deeper_levels(tmp_path):
    pdf = tmp_path / "book.pdf"
    _make_nested_pdf(pdf)
    # default levels read only the Part entries, so Chapter 5 is not found and the error says what was found
    with pytest.raises(ValueError, match="PART ONE"):
        build_passages(pdf, Config(backend="stub", only_chapters=[5], passage_drop_below_words=10))
    # with the chapters one level down, the chapter limit and the section exclusion both work
    cfg = Config(
        backend="stub", toc_chapter_level=2, toc_section_level=3, only_chapters=[5],
        exclude_sections=["Exercises", "Further Reading"], passage_drop_below_words=10,
    )
    passages, info = build_passages(pdf, cfg)
    assert {chapter_number(p.chapter) for p in passages} == {5}
    assert {section_title(p.section) for p in passages} == {"Accessing SQL", "Summary"}
    assert info["excluded_by_section"] == 2
    assert info["excluded_section_labels"] == ["Exercises", "Further Reading"]


# Phase 4 regression tests: independent of NLI and retrieval models.
def test_passage_maximum_is_strict_even_below_target_minimum():
    from verifier.textbook import segment
    cfg = Config(backend="stub", passage_min_words=100,
                 passage_max_words=150, passage_drop_below_words=1)
    first = "A " + "word " * 88 + "ends."
    second = "Another " + "word " * 78 + "ends."
    passages, dropped = segment([Block(first + " " + second, 1, "Chapter 5 X", "5.1 X")], cfg)
    assert [p.word_count for p in passages] == [90, 80]
    assert dropped == 0
    assert " ".join(p.text for p in passages) == first + " " + second


def test_cross_page_sentence_retains_ending_page():
    from verifier.textbook import segment
    cfg = Config(backend="stub", passage_drop_below_words=1)
    blocks = [Block("A trigger acts", 209, "Chapter 5 X", "5.3 X"),
              Block("when a condition is satisfied.", 210, "Chapter 5 X", "5.3 X")]
    passages, dropped = segment(blocks, cfg)
    assert len(passages) == 1 and dropped == 0
    assert passages[0].text == "A trigger acts when a condition is satisfied."
    assert (passages[0].page_start, passages[0].page_end) == (209, 210)


def test_reviewed_chapter5_layout():
    from pathlib import Path
    from verifier.chapter5_layout import SOURCE_SHA256
    from verifier.textbook import file_sha256, build_manifest
    source = Path(__file__).resolve().parents[1] / "data" / "textbook" / "chapter5_source.pdf"
    if not source.exists():
        pytest.skip("Reviewed Chapter 5 PDF not installed locally")
    assert file_sha256(source) == SOURCE_SHA256
    cfg = Config(backend="stub", only_chapters=[5], page_offset=182,
                 passage_drop_below_words=1)
    passages, info = build_passages(source, cfg)
    assert info["source_profile"] == "chapter5-layout-v1"
    assert info["pages_read"] == 56 and info["outline_entries"] == 0
    assert info["dropped_fragments"] == 0
    assert all(chapter_number(p.chapter) == 5 and 183 <= p.page_start <= p.page_end <= 238
               and p.word_count <= 150 for p in passages)
    assert min(p.page_start for p in passages) == 183
    assert max(p.page_end for p in passages) == 238
    # The floating Figure 5.11 must not interrupt the prose across pp. 209-210.
    continued = [p for p in passages if "The clauses referencing old table as" in p.text]
    assert continued and all((p.page_start, p.page_end) == (209, 210) for p in continued)
    assert all("create trigger setnull" not in p.text for p in continued)
    assert any("Figure 5.11" in (p.section or "") and "create trigger setnull" in p.text
               for p in passages)
    # Earlier prose on p. 206 is not mislabeled as Triggers.
    assert any("Several database systems today support external language routines" in p.text
               and (p.section or "").startswith("5.2.3") for p in passages)
    assert any("A trigger is a statement" in p.text and (p.section or "").startswith("5.3 ")
               for p in passages)
    assert any("site takes over processing from the primary system" in p.text
               and (p.section or "").startswith("5.3.3") for p in passages)
    assert all("PART 2 DATABASE DESIGN" not in p.text for p in passages)
    manifest = build_manifest(source, cfg, passages, info, "test-encoder")
    assert manifest["source_sha256"] == SOURCE_SHA256
    assert manifest["reading"]["source_profile"] == "chapter5-layout-v1"


def test_reviewed_chapter5_requires_correct_page_offset():
    from pathlib import Path
    source = Path(__file__).resolve().parents[1] / "data" / "textbook" / "chapter5_source.pdf"
    if not source.exists():
        pytest.skip("Reviewed Chapter 5 PDF not installed locally")
    with pytest.raises(ValueError, match="page_offset=182"):
        build_passages(source, Config(backend="stub", only_chapters=[5], page_offset=0))
