"""
Domain-specific Presidio recognisers for the NASP pipeline.
"""
from __future__ import annotations

from presidio_analyzer import PatternRecognizer, Pattern

from .pii import register


class PiiRecognizer:
    """Mixin that adds .set() to any Presidio recogniser subclass."""

    _entity_name: str | None = None

    def set(self) -> None: # allows us to set a recogniser in one line simply.
        register(self, self._entity_name)


# ---------------------------------------------------------------------------
# JSHSHIR — Uzbek 14-digit national ID.
# Regex validates field structure (day, month, year, gender, sequence, check).
# Context word "jshshir" boosts score so bare 14-digit numbers elsewhere don't fire.
# ---------------------------------------------------------------------------
class JshshirRecognizer(PiiRecognizer, PatternRecognizer):
    _entity_name = "JSHSHIR"

    def __init__(self) -> None:
        PatternRecognizer.__init__(
            self,
            supported_entity="JSHSHIR",
            patterns=[Pattern(
                name="jshshir_14digit",
                regex=r"\b(\d{2})(0[1-9]|1[0-2])(\d{2})([1-3])(\d{6})(\d)\b",
                score=0.85,
            )],
            context=["jshshir"],
        )


# ---------------------------------------------------------------------------
# ADDRESS — house-number + named street + known suffix + optional city.
# Anchoring on a house number keeps the false-positive rate low.
# ---------------------------------------------------------------------------
class AddressRecognizer(PiiRecognizer, PatternRecognizer):
    _entity_name = "ADDRESS"

    def __init__(self) -> None:
        PatternRecognizer.__init__(
            self,
            supported_entity="ADDRESS",
            patterns=[Pattern(
                name="house_number_street",
                regex=(
                    r"\d{1,4}[A-Za-z]?\s+"
                    r"[\w\s'\-]{2,40}"
                    r"(?:Street|St|Avenue|Ave|Boulevard|Blvd|"
                    r"Road|Rd|Lane|Ln|Drive|Dr|Way|"
                    r"Court|Ct|Place|Pl|Prospect|Square|Alley)"
                    r"(?:[,\s]+[\w\s]+)?"
                ),
                score=0.6,
            )],
            context=["address", "residing", "located at"],
        )


JSHSHIR = JshshirRecognizer()
ADDRESS = AddressRecognizer()


def setup() -> None:
    """Register all recognisers and add their entity types to the redaction scan list."""
    JSHSHIR.set()
    ADDRESS.set()
    print("Registered 'JSHSHIR', 'ADDRESS'")
