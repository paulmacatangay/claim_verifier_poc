"""Decision rule (thesis Eq. 3.11).

With E the highest entailment probability and C the highest contradiction
probability over the top-k retrieved passages:

    Supported             if E >= tau_E and E > C
    Contradicted          if C >= tau_C and C > E
    Insufficient Evidence otherwise
"""

from __future__ import annotations

from dataclasses import dataclass

from .nli import NLIScores

SUPPORTED = "Supported"
CONTRADICTED = "Contradicted"
INSUFFICIENT = "Insufficient Evidence"
LABELS = (SUPPORTED, CONTRADICTED, INSUFFICIENT)


@dataclass
class Decision:
    label: str
    entailment: float            # E
    contradiction: float         # C
    best_entail_index: int       # index (0-based) of the passage that gave E
    best_contra_index: int       # index (0-based) of the passage that gave C
    reason: str
    conflict_flag: bool = False

    @property
    def review_flag(self) -> bool:
        """Non-supported claims and strong opposing NLI signals require review."""
        return self.label != SUPPORTED or self.conflict_flag


def decide(scores: list[NLIScores], tau_entail: float, tau_contra: float) -> Decision:
    if not scores:
        raise ValueError("at least one NLI score is required")
    best_e = max(range(len(scores)), key=lambda i: scores[i].entailment)
    best_c = max(range(len(scores)), key=lambda i: scores[i].contradiction)
    e = scores[best_e].entailment
    c = scores[best_c].contradiction

    # Keep the thesis decision rule unchanged. Conflict is reporting-only.
    conflict = e >= tau_entail and c >= tau_contra
    # Six decimals for readability; use round-trip precision when rounding
    # would hide a strict comparison or a threshold boundary.
    values = (e, c, tau_entail, tau_contra)
    fmt = ".6f"
    if any(a != b and format(a, fmt) == format(b, fmt)
           for a in values for b in values):
        fmt = ""
    if e >= tau_entail and e > c:
        label = SUPPORTED
        reason = f"E={e:{fmt}} reached tau_E={tau_entail:{fmt}} and exceeds C={c:{fmt}}."
    elif c >= tau_contra and c > e:
        label = CONTRADICTED
        reason = f"C={c:{fmt}} reached tau_C={tau_contra:{fmt}} and exceeds E={e:{fmt}}."
    else:
        label = INSUFFICIENT
        reason = (
            f"Neither rule fired: E={e:{fmt}} (tau_E={tau_entail:{fmt}}), C={c:{fmt}} (tau_C={tau_contra:{fmt}}). "
            "The original decision rule does not establish a definitive verdict from these scores."
        )
    if conflict:
        reason += " Strong opposing NLI signals detected; manual review required."
    return Decision(label, e, c, best_e, best_c, reason, conflict_flag=conflict)
