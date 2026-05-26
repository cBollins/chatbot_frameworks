from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from presidio_analyzer import AnalyzerEngine, RecognizerResult
    from presidio_anonymizer import AnonymizerEngine, DeanonymizeEngine

_analyzer: AnalyzerEngine | None = None
_anonymizer: AnonymizerEngine | None = None
_deanonymizer: DeanonymizeEngine | None = None

ENTITIES = ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "LOCATION", "ADDRESS"]

# Document field labels that spaCy's NER mis-tags as PERSON (all-caps foreign words
# look like names to the model). Matched case-insensitively against the full span text.
_NON_PERSON_LABELS: frozenset[str] = frozenset({"jshshir", "snils", "inn"})

# Street/road suffixes — a PERSON span that contains or is immediately followed by
# one of these is a named street, not a person (e.g. "Amir Temur Street").
_STREET_SUFFIXES = re.compile(
    r"\b(Street|St|Avenue|Ave|Boulevard|Blvd|Road|Rd|Lane|Ln|Drive|Dr|"
    r"Way|Court|Ct|Place|Pl|Alley|Prospect|Highway|Hwy|Square|Passage)\b",
    re.IGNORECASE,
)


def _get_engines() -> tuple[AnalyzerEngine, AnonymizerEngine]:
    global _analyzer, _anonymizer
    if _analyzer is not None and _anonymizer is not None:
        return _analyzer, _anonymizer

    try:
        from presidio_analyzer import AnalyzerEngine
        from presidio_anonymizer import AnonymizerEngine
    except ImportError as e:
        raise ImportError(
            "presidio-analyzer and presidio-anonymizer are required for PII redaction. "
            "Run: pip install presidio-analyzer presidio-anonymizer"
        ) from e

    from presidio_analyzer import PatternRecognizer, Pattern

    _analyzer = AnalyzerEngine()
    _anonymizer = AnonymizerEngine()

    # Street address with house number: captures "52 Northern St, Leicester" as a
    # single ADDRESS span so the leading number isn't left in plaintext.
    _analyzer.registry.add_recognizer(PatternRecognizer(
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
    ))

    return _analyzer, _anonymizer


def _get_deanonymizer() -> DeanonymizeEngine:
    global _deanonymizer
    if _deanonymizer is not None:
        return _deanonymizer
    _get_engines()  # ensure presidio is installed
    from presidio_anonymizer import DeanonymizeEngine
    _deanonymizer = DeanonymizeEngine()
    return _deanonymizer


def _remove_subspans(results: list[RecognizerResult]) -> list[RecognizerResult]:
    """Drop results that are entirely contained within a longer result at the same position.

    Prevents double-counting when e.g. a URL span is nested inside an EMAIL_ADDRESS span.
    """
    sorted_results = sorted(results, key=lambda r: (r.start, -(r.end - r.start)))
    kept: list[RecognizerResult] = []
    for r in sorted_results:
        if not any(
            other.start <= r.start and other.end >= r.end and other is not r
            for other in kept
        ):
            kept.append(r)
    return kept


def _filter_false_positives(
    text: str, results: list[RecognizerResult]
) -> list[RecognizerResult]:
    filtered = []
    for result in results:
        if result.entity_type == "PERSON":
            matched = text[result.start : result.end]
            # Known document labels mis-tagged as names (e.g. "JSHSHIR")
            if matched.strip().lower() in _NON_PERSON_LABELS:
                continue
            # Named streets: check the matched span and a short lookahead window
            lookahead = matched + " " + text[result.end : result.end + 15]
            if _STREET_SUFFIXES.search(lookahead):
                continue
        filtered.append(result)
    return filtered


def collapse_isolated_letter_sequences(text: str) -> str:
    """Remove spaces between runs of 2+ isolated single letters.

    Converts spelled-out names into a form spaCy can recognise:
    "that's J A M E S, S T U A R T" -> "that's JAMES, STUART"
    """
    return re.sub(
        r"(?<!')\b[A-Za-z]\b(?:\s+\b[A-Za-z]\b)+",
        lambda m: "".join(m.group().split()),
        text,
    )


def redact(text: str, language: str = "en", preprocess: bool = False) -> str:
    """Detect and replace PII in text. Returns the redacted string unchanged if no PII found.

    preprocess=True collapses spelled-out sequences before analysis so that
    spaCy's NER can detect names like "J A M E S" -> "JAMES" -> <PERSON>.
    """
    if preprocess:
        text = collapse_isolated_letter_sequences(text)
    analyzer, anonymizer = _get_engines()
    results = analyzer.analyze(text=text, entities=ENTITIES, language=language)
    if not results:
        return text
    results = _filter_false_positives(text, _remove_subspans(results))
    if not results:
        return text
    return anonymizer.anonymize(text=text, analyzer_results=results).text


def add_recognizer(recognizer) -> None:
    """Register an additional Presidio recognizer without touching the ENTITIES scan list."""
    analyzer, _ = _get_engines()
    analyzer.registry.add_recognizer(recognizer)


def register(recognizer, entity_name: str | None = None) -> None:
    """Register a recognizer and add its entity type to the redaction scan list.

    Use this instead of add_recognizer() when adding a new entity type so that
    redact() will actually detect and replace it.
    """
    add_recognizer(recognizer)
    if entity_name and entity_name not in ENTITIES:
        ENTITIES.append(entity_name)


class Anon:
    """Pseudonymise text with AES encryption and restore it on demand.

    Usage::

        anon = Anon("My name is John Smith", key="WmZq4t7w!z%C&F)J")
        anon.display    # "My name is <PERSON>"
        anon.output     # "My name is <ciphertoken>"
        anon.input      # "My name is John Smith"
        anon.decrypt()  # "My name is John Smith"

    The key must be exactly 16, 24, or 32 characters (AES-128 / 192 / 256).
    Pass ``preprocess=True`` to collapse spelled-out names ("J O H N" → "JOHN")
    before analysis.
    """

    def __init__(
        self,
        text: str,
        key: str,
        language: str = "en",
        preprocess: bool = False,
    ) -> None:
        if len(key) not in (16, 24, 32):
            raise ValueError("key must be exactly 16, 24, or 32 characters (AES-128/192/256)")

        self._input = text
        self._key = key

        analyzed = collapse_isolated_letter_sequences(text) if preprocess else text
        self._analyzed_text = analyzed

        analyzer, anonymizer = _get_engines()
        raw = analyzer.analyze(text=analyzed, entities=ENTITIES, language=language)
        clean = _filter_false_positives(analyzed, _remove_subspans(raw))
        self._results = clean

        self._anon_result = None
        self._display_result = None

        if not clean:
            return

        from presidio_anonymizer.entities import OperatorConfig

        self._anon_result = anonymizer.anonymize(
            text=analyzed,
            analyzer_results=clean,
            operators={"DEFAULT": OperatorConfig("encrypt", {"key": key})},
        )
        self._display_result = anonymizer.anonymize(
            text=analyzed,
            analyzer_results=clean,
            operators={"DEFAULT": OperatorConfig("replace", {})},
        )

    # ------------------------------------------------------------------
    # Core views
    # ------------------------------------------------------------------

    @property
    def input(self) -> str:
        """Original text as supplied."""
        return self._input

    @property
    def output(self) -> str:
        """Text with PII replaced by AES ciphertokens — safe to store or transmit."""
        return self._anon_result.text if self._anon_result else self._input

    @property
    def display(self) -> str:
        """Human-readable text with ``<ENTITY_TYPE>`` placeholders — for logs and UI."""
        return self._display_result.text if self._display_result else self._input

    @property
    def wrapped(self) -> str:
        """Encrypted text with each ciphertoken enclosed in ``[brackets]`` for visual inspection."""
        if not self._anon_result:
            return self._input
        result = self._anon_result.text
        for item in self._anon_result.items:
            result = result.replace(item.text, f"[{item.text}]")
        return result

    # ------------------------------------------------------------------
    # Entity metadata
    # ------------------------------------------------------------------

    @property
    def entities(self) -> list[dict]:
        """Detected PII entities as dicts with keys: type, text, start, end, score."""
        return [
            {
                "type": r.entity_type,
                "text": self._analyzed_text[r.start : r.end],
                "start": r.start,
                "end": r.end,
                "score": r.score,
            }
            for r in self._results
        ]

    @property
    def entity_types(self) -> frozenset[str]:
        """Unique set of detected entity type names (e.g. ``frozenset({'PERSON', 'EMAIL_ADDRESS'})``)."""
        return frozenset(r.entity_type for r in self._results)

    @property
    def count(self) -> int:
        """Number of PII entities detected."""
        return len(self._results)

    @property
    def has_pii(self) -> bool:
        """``True`` if at least one PII entity was detected."""
        return bool(self._results)

    @property
    def items(self):
        """Raw Presidio ``AnonymizeResponse.items`` — encrypted entity metadata.  For advanced use."""
        return self._anon_result.items if self._anon_result else []

    # ------------------------------------------------------------------
    # Decryption
    # ------------------------------------------------------------------

    def decrypt(self) -> str:
        """Decrypt ``output`` back to the original plaintext."""
        if not self._anon_result:
            return self._input
        from presidio_anonymizer.entities import OperatorConfig

        result = _get_deanonymizer().deanonymize(
            text=self._anon_result.text,
            entities=self._anon_result.items,
            operators={"DEFAULT": OperatorConfig("decrypt", {"key": self._key})},
        )
        return result.text

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def summary(self) -> None:
        """Print a formatted analysis: input → entities → output → display → decrypted."""
        print(f"Input:\n{self._input}\n---")
        if not self.has_pii:
            print("No PII detected.")
            return
        print("Detected entities:")
        for i, e in enumerate(self.entities, 1):
            print(f"  {i}: {e['type']} {e['text']!r} (score: {e['score']:.2f})")
        print(f"---\nOutput (encrypted):\n{self.output}\n---")
        print(f"Display:\n{self.display}\n---")
        print(f"Decrypted:\n{self.decrypt()}")

    def __repr__(self) -> str:
        return f"Anon(count={self.count}, has_pii={self.has_pii})"

    def __bool__(self) -> bool:
        return self.has_pii

    def __len__(self) -> int:
        return self.count
