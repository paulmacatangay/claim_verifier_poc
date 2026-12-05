"""Atomic claim extraction (thesis Section 3.2.2).

spaCy's dependency parser finds sentences and clauses; rule-based decomposition
splits coordinated main clauses when the existing rules permit it. Potentially
context-dependent references are preserved and flagged, never replaced: no
pronoun is rewritten and no missing antecedent is inferred.

A relative pronoun whose antecedent the parser places in the same sentence
("an attribute that uniquely identifies a tuple") is not a contextual
reference and is not flagged. A demonstrative or personal pronoun that needs
an earlier sentence ("That prevents SQL injection.") is flagged.

The rules aim to preserve entities, values, negation and conditional scope.
Potentially shared conditions and unresolved compound actions are retained as
whole statements and flagged for manual decomposition. These checks are
heuristics, not a guarantee of atomicity or correct interpretation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Single authoritative text of the parser warning. A claim that carries only this
# warning is still verified (and flagged for review); every other extraction
# warning concerns meaning, so the pipeline withholds the claim.
PARSER_WARNING = "the parser found no clear subject or verb; check this claim"
NON_BLOCKING_WARNINGS = frozenset({PARSER_WARNING})

_SUBJECTS = {"nsubj", "nsubjpass", "csubj", "csubjpass", "expl"}
_SPLIT_CONJUNCTIONS = {"and", "but"}
_SINGULAR_PRONOUNS = {"it", "this", "that"}
_PLURAL_PRONOUNS = {"they", "these", "those"}
_OBJECT_PRONOUNS = {"it", "they", "them", "this", "these", "those"}
_COMPLEMENT_DEPS = {"attr", "acomp", "dobj", "obj", "prep", "xcomp", "ccomp", "oprd", "agent", "dative"}
_LEADING_ADJUNCTS = {"prep", "advmod", "advcl", "npadvmod", "mark"}


@dataclass
class ExtractedClaim:
    text: str
    sentence: str
    source_start: int
    source_end: int
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class SkippedSentence:
    """A source sentence (or semicolon piece) that was not verified.

    ``claim`` is None when the whole sentence was screened out (a question, a
    heading). When the pipeline withholds one claim candidate, ``text`` is still the
    source sentence and ``claim`` holds that candidate, so two candidates withheld
    from the same sentence stay distinct records."""

    text: str
    reason: str
    source_start: int
    source_end: int
    claim: str | None = None


@dataclass
class ExtractionResult:
    claims: list[ExtractedClaim]
    skipped: list[SkippedSentence]


class ClaimExtractor:
    def __init__(self, model: str = "en_core_web_sm") -> None:
        try:
            import spacy
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError("pip install spacy to extract claims") from exc
        try:
            self.nlp = spacy.load(model)
        except OSError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(f"spaCy model {model!r} is missing: python -m spacy download {model}") from exc
        self.model_name = model

    # ------------------------------------------------------------------
    def extract(self, text: str) -> ExtractionResult:
        doc = self.nlp(text)
        claims: list[ExtractedClaim] = []
        skipped: list[SkippedSentence] = []
        seen: set[str] = set()

        for sent in doc.sents:
            raw = sent.text
            sentence = raw.strip()
            if not sentence:
                continue
            start = sent.start_char + (len(raw) - len(raw.lstrip()))
            end = start + len(sentence)
            pieces = (
                [self.nlp(p.strip())[:] for p in sentence.split(";") if p.strip()]
                if ";" in sentence
                else [sent]
            )
            for span in pieces:
                reason, parser_warning = self._screen(span)
                if reason:
                    skipped.append(SkippedSentence(span.text.strip(), reason, start, end))
                    continue
                warnings = self._reference_warnings(span)
                if parser_warning:
                    warnings.append((None, parser_warning))
                clauses = self._split_clauses(span)

                # Phase 3: do not guess the scope of a condition in a
                # coordinated statement, even if the parser did not split it.
                words = {token.lower_ for token in span}
                has_coordination = bool(words & {"and", "but", "or"})
                has_condition = bool(
                    words & {"if", "when", "whenever", "unless", "provided"}
                )

                if has_coordination and has_condition:
                    clauses = [(
                        self._render(list(span)),
                        {token.i for token in span},
                    )]
                    warnings.append((
                        None,
                        "Possible shared condition; manual decomposition required",
                    ))

                # Flag unresolved lists of actions and coordinated verbs
                # without attempting a potentially meaning-changing rewrite.
                elif has_coordination and len(clauses) == 1:
                    coordinated_verbs = any(
                        token.dep_ == "conj" and token.pos_ in {"VERB", "AUX"}
                        for token in span
                    )
                    gerunds = sum(token.tag_ == "VBG" for token in span)
                    if coordinated_verbs or gerunds >= 2:
                        warnings.append((
                            None,
                            "Possible compound claim; manual decomposition required",
                        ))

                for clause, token_ids in clauses:
                    key = clause.casefold()
                    if key in seen:
                        continue
                    seen.add(key)
                    claims.append(
                        ExtractedClaim(
                            clause,
                            sentence,
                            start,
                            end,
                            [m for i, m in warnings if i is None or i in token_ids],
                        )
                    )
        return ExtractionResult(claims, skipped)

    # ------------------------------------------------------------------
    @staticmethod
    def _screen(span) -> tuple[str | None, str | None]:
        """Return (skip_reason, warning). A sentence is skipped only when it clearly is not a
        factual statement; when the parser is unsure the sentence is kept and flagged, so that
        no claim is silently lost."""
        text = span.text.strip()
        if text.endswith("?"):
            return "question", None
        if len([t for t in span if t.is_alpha]) < 3:
            return "too short to be a claim", None
        has_verb = any(t.pos_ in ("VERB", "AUX") for t in span)
        has_subject = any(t.dep_ in _SUBJECTS for t in span)
        if has_verb and has_subject:
            return None, None
        if has_verb and span.root.tag_ == "VB":
            return "instruction, not a factual statement", None
        if text.endswith("."):
            return None, PARSER_WARNING
        return "no clear subject or verb (heading or fragment)", None

    # ------------------------------------------------------------------
    @staticmethod
    def _has_local_antecedent(span, pronoun) -> bool:
        """True when ``pronoun`` is a relative pronoun whose antecedent is in the same span.

        The decision uses the dependency parse only: the pronoun must be tagged relative
        (PronType=Rel, or the WDT/WP tag), its head must open a relative clause (relcl),
        and the noun that clause modifies must come earlier in the same span. A
        demonstrative ("That prevents SQL injection.") fails the first test, and a
        relative pronoun the parser did not attach to a preceding noun fails the others,
        so both stay flagged. Nothing is replaced and no antecedent is guessed."""
        is_relative = "Rel" in pronoun.morph.get("PronType") or pronoun.tag_ in ("WDT", "WP")
        clause = pronoun.head
        if not is_relative or clause.dep_ != "relcl":
            return False
        antecedent = clause.head
        return antecedent.pos_ in ("NOUN", "PROPN") and span.start <= antecedent.i < pronoun.i

    def _reference_warnings(self, span) -> list[tuple[int | None, str]]:
        """Warnings for references that may depend on context, as (token index, message)."""
        warnings: list[tuple[int | None, str]] = []

        for token in span:
            lower = token.lower_

            if (
                token.pos_ == "PRON"
                and token.dep_ in ("nsubj", "nsubjpass")
                and lower in (
                    _SINGULAR_PRONOUNS | _PLURAL_PRONOUNS
                )
            ):
                if self._has_local_antecedent(span, token):
                    continue  # relative pronoun resolved inside this sentence
                warnings.append(
                    (
                        token.i,
                        f"Reference '{token.text}' requires manual confirmation"
                    )
                )

            elif (
                token.pos_ == "PRON"
                and lower in _OBJECT_PRONOUNS
                and token.dep_ not in _SUBJECTS
            ):
                warnings.append(
                    (
                        token.i,
                        f"Pronoun '{token.text}' may need context"
                    )
                )

            elif (
                token.dep_ == "det"
                and lower in {"this", "these", "those"}
                and token.i == span.start
            ):
                warnings.append(
                    (
                        token.i,
                        f"Context-dependent reference: "
                        f"'{token.text} {token.head.text}'"
                    )
                )

        return warnings

    # ------------------------------------------------------------------
    @staticmethod
    def _render(tokens) -> str:
        pieces = []
        for token in sorted(tokens, key=lambda t: t.i):
            pieces.append(token.text + token.whitespace_)
        text = "".join(pieces)
        text = re.sub(r"\s+", " ", text).strip()
        text = re.sub(r"\s+([,.;:?!)])", r"\1", text)
        text = text.strip(" ,;:")
        if not text:
            return ""
        text = text[0].upper() + text[1:]
        if text[-1] not in ".!?":
            text += "."
        return text

    def _split_clauses(self, span) -> list[tuple[str, set[int]]]:
        """Return (claim text, indices of the tokens it was built from) for each clause."""
        whole = [(self._render(list(span)), {t.i for t in span})]
        root = span.root
        verbs = [root] + [
            t for t in root.conjuncts if t.pos_ in ("VERB", "AUX") and t.i != root.i and span.start <= t.i < span.end
        ]
        if len(verbs) < 2:
            return whole
        coordinators = [t for t in span if t.dep_ == "cc" and t.head in verbs]
        if not coordinators or any(c.lower_ not in _SPLIT_CONJUNCTIONS for c in coordinators):
            return whole

        root_subject = next((c for c in root.children if c.dep_ in _SUBJECTS), None)
        if root_subject is None:
            return whole
        root_aux = [c for c in root.children if c.dep_ in ("aux", "auxpass")]
        root_negated = any(c.dep_ == "neg" for c in root.children)
        leading = [c for c in root.children if c.dep_ in _LEADING_ADJUNCTS and c.i < root_subject.i]

        for verb in verbs[1:]:
            children = list(verb.children)
            own_subject = any(c.dep_ in _SUBJECTS for c in children)
            own_aux = any(c.dep_ in ("aux", "auxpass") for c in children)
            if not own_subject and (root_negated and not own_aux):
                return whole  # negation may scope over both clauses
            if not own_subject and leading:
                return whole  # a leading adjunct may scope over both clauses
        for verb in verbs:
            if verb.lemma_ in {"be", "do", "have"}:
                if not any(c.dep_ in _COMPLEMENT_DEPS for c in verb.children):
                    return whole  # ellipsis, the clause has no content of its own

        owned: dict[int, set[int]] = {}
        for verb in verbs:
            tokens = {t.i for t in verb.subtree if span.start <= t.i < span.end}
            for other in verbs:
                if other.i != verb.i and other.i in tokens:
                    tokens -= {t.i for t in other.subtree}
            tokens -= {c.i for c in coordinators}
            owned[verb.i] = tokens

        clauses: list[tuple[str, set[int]]] = []
        for verb in verbs:
            tokens = [span.doc[i] for i in owned[verb.i]]
            if verb.i != root.i:
                own_subject = any(c.dep_ in _SUBJECTS for c in verb.children)
                own_aux = any(c.dep_ in ("aux", "auxpass") for c in verb.children)
                prefix: list = []
                if not own_subject:
                    prefix += [t for t in root_subject.subtree if span.start <= t.i < span.end]
                    if not own_aux:
                        prefix += root_aux
                tokens = prefix + tokens
            text = self._render(tokens)
            if len(re.findall(r"[A-Za-z]+", text)) < 3:
                return whole
            clauses.append((text, {t.i for t in tokens}))
        return clauses
