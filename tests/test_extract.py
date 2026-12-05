import pytest

from verifier.extract import ClaimExtractor


@pytest.fixture(scope="module")
def extractor(spacy_model):
    return ClaimExtractor(spacy_model)


def claims(extractor, text):
    return [c.text for c in extractor.extract(text).claims]


def test_questions_and_instructions_are_skipped_with_a_reason(extractor):
    result = extractor.extract("What is a primary key? Define a primary key.")
    assert result.claims == []
    assert {s.reason for s in result.skipped} == {"question", "instruction, not a factual statement"}


def test_negation_is_never_dropped(extractor):
    assert claims(extractor, "A view does not store data.") == ["A view does not store data."]


def test_shared_negation_is_not_split(extractor):
    text = "A view does not store data and has no index."
    assert claims(extractor, text) == [text]


def test_ellipsis_is_not_split(extractor):
    text = "A view stores no data, but a materialized view does."
    assert claims(extractor, text) == [text]


def test_compound_sentence_is_split_into_atomic_claims(extractor):
    out = claims(extractor, "A primary key uniquely identifies each tuple, and a relation has only one primary key.")
    assert out == ["A primary key uniquely identifies each tuple.", "A relation has only one primary key."]



def test_semicolon_splits_and_pronoun_is_preserved(extractor):
    out = claims(
        extractor,
        "Atomicity is enforced by the concurrency control system; durability is guaranteed by logging."
    )
    assert out == [
        "Atomicity is enforced by the concurrency control system.",
        "Durability is guaranteed by logging."
    ]
    result = extractor.extract(
        "Normalization reduces redundancy but it can increase the number of joins."
    )
    assert [c.text for c in result.claims] == [
        "Normalization reduces redundancy.",
        "It can increase the number of joins."
    ]
    assert result.claims[0].warnings == []
    assert result.claims[1].warnings
    assert result.claims[1].notes == []


def test_ambiguous_pronoun_is_not_rewritten(extractor):
    result = extractor.extract(
        "A relation has a primary key. It must be unique."
    )
    second = result.claims[1]
    assert second.text == "It must be unique."
    assert second.warnings




def test_unresolvable_pronoun_is_kept_with_a_warning(extractor):
    result = extractor.extract("It is simple.")
    assert [c.text for c in result.claims] == [
        "It is simple."
    ]
    assert any(
        "requires manual confirmation" in warning
        for warning in result.claims[0].warnings
    )
    assert result.claims[0].notes == []



def test_headings_and_fragments_are_skipped(extractor):
    assert extractor.extract("Chapter 3").claims == []


def test_source_offsets_point_back_into_the_submitted_text(extractor):
    text = "A view is a virtual relation.   Indexes speed up lookups by key."
    for claim in extractor.extract(text).claims:
        assert text[claim.source_start : claim.source_end] == claim.sentence


def test_duplicate_claims_are_reported_once(extractor):
    out = claims(extractor, "A view is a virtual relation. A view is a virtual relation.")
    assert out == ["A view is a virtual relation."]


def test_missing_model_gives_a_clear_error():
    with pytest.raises(RuntimeError, match="spacy download"):
        ClaimExtractor("no_such_model_xyz")

def test_shared_condition_is_not_dropped(extractor):
    text = (
        "A trigger records changes and sends alerts "
        "when a condition is satisfied."
    )

    result = extractor.extract(text)

    assert len(result.claims) == 1
    assert result.claims[0].text == text

    assert any(
        "shared condition" in warning
        for warning in result.claims[0].warnings
    )


def test_compound_action_list_requires_review(extractor):
    text = (
        "Triggers are useful for enforcing business "
        "rules, maintaining audit logs, and keeping "
        "derived data consistent."
    )

    result = extractor.extract(text)

    assert len(result.claims) == 1
    assert result.claims[0].text == text

    assert any(
        "compound claim" in warning
        for warning in result.claims[0].warnings
    )


# --- relative pronouns versus contextual references (pre-evaluation correction) -----------
# Run on both parsers the project uses. en_core_web_md is the model in config.phase4.json.

def _load_extractor(model):
    spacy = pytest.importorskip("spacy")
    try:
        spacy.load(model)
    except OSError:
        pytest.skip(f"spaCy model {model} is not installed")
    return ClaimExtractor(model)


@pytest.fixture(scope="module", params=["en_core_web_sm", "en_core_web_md"])
def any_extractor(request):
    return _load_extractor(request.param)


LOCAL_RELATIVE_CLAUSES = [
    "A primary key is an attribute that uniquely identifies a tuple.",
    "A trigger is a database mechanism that executes automatically in response to a specified event.",
    "A prepared statement is an SQL statement that accepts parameter values.",
    "A cursor, which provides access to query results, allows rows to be processed individually.",
    "The procedure accepts a parameter that cannot be null.",
]

UNRESOLVED_REFERENCES = [
    ("It can be used to retrieve query results.", "Reference 'It' requires manual confirmation"),
    ("This mechanism improves performance.", "Context-dependent reference: 'This mechanism'"),
    ("That prevents SQL injection.", "Reference 'That' requires manual confirmation"),
]


@pytest.mark.parametrize("text", LOCAL_RELATIVE_CLAUSES)
def test_relative_pronoun_with_local_antecedent_is_not_a_reference(any_extractor, text):
    result = any_extractor.extract(text)
    claim, = result.claims
    # the claim is kept whole and word for word: negation ("cannot"), qualifiers and the
    # relative clause itself are preserved, and the sentence is not split
    assert claim.text == text
    assert not [w for w in claim.warnings if "Reference" in w or "reference" in w]
    assert claim.notes == []


@pytest.mark.parametrize("text, warning", UNRESOLVED_REFERENCES)
def test_standalone_contextual_reference_is_still_flagged(any_extractor, text, warning):
    claim, = any_extractor.extract(text).claims
    assert claim.text == text  # not rewritten, no antecedent invented
    assert warning in claim.warnings


def test_relative_pronoun_check_uses_the_parse_not_the_word(any_extractor):
    # "that" is still a watched pronoun: as a demonstrative subject it stays flagged,
    # while the same word introducing a relative clause on a preceding noun does not.
    demonstrative, = any_extractor.extract("That is the main advantage of triggers.").claims
    relative, = any_extractor.extract("A view is a relation that is derived from a query.").claims
    assert any("'That'" in w for w in demonstrative.warnings)
    assert not any("'that'" in w for w in relative.warnings)


def test_pronoun_subject_inside_relative_clause_context_is_still_flagged(any_extractor):
    # The relative clause is resolved locally, but "It" still needs the previous sentence.
    result = any_extractor.extract("A table stores rows. It has a key that identifies each row.")
    second = result.claims[1]
    assert second.text == "It has a key that identifies each row."
    assert "Reference 'It' requires manual confirmation" in second.warnings
    assert not any("'that'" in w for w in second.warnings)


def test_regardless_qualifier_is_preserved(any_extractor):
    from verifier.extract import NON_BLOCKING_WARNINGS

    text = ("A statement-level trigger executes once for the triggering statement, "
            "regardless of the number of rows affected.")
    claim, = any_extractor.extract(text).claims
    assert claim.text == text
    # at most the parser warning, which still lets the claim be verified
    assert set(claim.warnings) <= NON_BLOCKING_WARNINGS


def test_parser_warning_text_comes_from_the_shared_constant(any_extractor):
    from verifier.extract import NON_BLOCKING_WARNINGS, PARSER_WARNING

    assert NON_BLOCKING_WARNINGS == {PARSER_WARNING}
    # _screen is the only producer of the parser warning
    span = any_extractor.nlp("Very fast lookups on indexed columns.")[:]
    reason, warning = any_extractor._screen(span)
    assert reason is None and warning is PARSER_WARNING
