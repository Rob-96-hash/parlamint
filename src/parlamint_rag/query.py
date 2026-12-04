"""Self-query: find speaker and party names in a question and turn them into search filters.

A question like "Wovor warnte Pamela Rendi-Wagner?" names a speaker, but speaker names are
stored as metadata, not in the chunk text. Vector search can therefore only match the topic
and returns passages by other speakers (q19 in the evaluation). Detecting the name and
filtering on it fixes this without computing new embeddings.

The detection is deliberately simple and deterministic (string matching, no LLM):
- Speaker, in this order:
  1. the full name ("Pamela Rendi-Wagner", "Herbert Kickl"),
  2. a surname after a title or form of address ("Ministerin Köstinger", "Herr Kickl"),
  3. a surname on its own ("Was sagte Kickl ..."), except surnames that are also ordinary
     words or first names (Kurz, Herr, Kern, Wiener, Werner ...): those need a title.
  A surname inside a double name does not count ("Wagner" in "Rendi-Wagner"), and neither
  does a first name that is part of a full-name match ("Herbert" in "Herbert Kickl").
- Party: used only if exactly one party is named and no speaker was found, because in
  "Was sagte Kickl über die ÖVP?" the ÖVP is the topic, not the speaker's party.
- Years are NOT turned into filters. In the evaluation set, the year in a question often
  differs from the year of the speech (a budget for 2022 is debated in 2021).
"""

import re
from collections import defaultdict

PARTY_PATTERNS = {
    "ÖVP": r"\bÖVP\b",
    "SPÖ": r"\bSPÖ\b",
    "FPÖ": r"\bFPÖ\b",
    "NEOS": r"\bNEOS\b",
    "JETZT": r"\bJETZT\b|\bListe Pilz\b",
    # "Grüne" and "Grünen" as a noun; the adjective "grüne" is lower case
    "Grüne": r"\bGrünen?\b",
}

# Surnames of speakers that are also German words, adjectives at the start of a sentence
# or first names ("Kurz gesagt", "Wiener U-Bahn", "Kern der Reform", "Werner Kogler").
# They count only after a title ("Bundeskanzler Kurz") or as part of a full name.
AMBIGUOUS_SURNAMES = {
    "Becher", "Bernhard", "Fischer", "Fuchs", "Fürst", "Graf", "Hammer", "Heide", "Herbert",
    "Herr", "Kaufmann", "Kern", "Kopf", "Kurz", "List", "Maurer", "Melchior", "Müller", "Pilz",
    "Prinz", "Rauch", "Reiter", "Schatz", "Schnabel", "Schwarz", "Seidl", "Silvan", "Singer",
    "Stark", "Stefan", "Wagner", "Wassermann", "Weber", "Werner", "Wiener", "Wurm",
}

# A capitalised word, including double names ("Rendi-Wagner"); not part of a longer word
NAME = r"[A-ZÄÖÜ]\w*(?:-[A-ZÄÖÜ]\w*)*"
WORD_RE = re.compile(rf"(?<![\w-])({NAME})(?![\w-])")

# Titles and forms of address after which any surname counts as a speaker name
TITLES = (
    "Abgeordneter|Abgeordneten|Abgeordnete|Bundesministerin|Bundesminister|Ministerin|Minister|"
    "Bundeskanzlerin|Bundeskanzler|Vizekanzlerin|Vizekanzler|Staatssekretärin|Staatssekretär|"
    "Klubobfrau|Klubobmann|Präsidentin|Präsident|Frau|Herrn|Herr"
)
# One or more titles ("Frau Ministerin"), optional academic degrees, then the name
TITLE_NAME_RE = re.compile(rf"\b(?:(?:{TITLES})\s+)+(?:(?:Dr|Mag|DI|Ing)\.\s*)*({NAME})")


class SpeakerIndex:
    """Speaker names as stored in Qdrant ("Surname, First names"), searchable in a question."""

    def __init__(self, names: list[str]) -> None:
        """Prepare one pattern per full-name variant and a lookup table by surname."""
        self.full_name_patterns = []
        self.by_surname = defaultdict(list)
        for name in names:
            surname, _, first_names = (part.strip() for part in name.partition(","))
            self.by_surname[surname].append(name)
            # "Kai Jan Krainer" and "Kai Krainer"; a trailing "s" allows the genitive
            variants = {first_names, first_names.split()[0]} if first_names else set()
            for first in variants:
                pattern = re.compile(rf"(?<![\w-]){re.escape(first)} {re.escape(surname)}s?(?![\w-])")
                self.full_name_patterns.append((pattern, name))

    def lookup(self, word: str) -> list[str]:
        """Speakers with this surname; also tries the word without a genitive "s"."""
        for candidate in (word, word.removesuffix("s")):
            if candidate in self.by_surname:
                # Surnames shared by two speakers (Hammer, Strache) return both
                return self.by_surname[candidate]
        return []

    def find(self, question: str) -> list[str]:
        """All speaker names (as stored in Qdrant) that the question mentions."""
        found = set()
        # 1. Full names; remember where they are, so their parts are not matched again
        taken = []
        for pattern, name in self.full_name_patterns:
            for match in pattern.finditer(question):
                found.add(name)
                taken.append(match.span())
        def inside_full_name(match: re.Match) -> bool:
            """True if the matched name is part of a full-name match ("Werner" in
            "Vizekanzler Werner Kogler")."""
            start, end = match.span(1)
            return any(a <= start and end <= b for a, b in taken)

        # 2. A surname after a title: also the ambiguous ones ("Bundeskanzler Kurz")
        for match in TITLE_NAME_RE.finditer(question):
            if not inside_full_name(match):
                found.update(self.lookup(match.group(1)))
        # 3. A surname on its own, unless it is also an ordinary word or a first name
        for match in WORD_RE.finditer(question):
            word = match.group(1)
            if not inside_full_name(match) and word.removesuffix("s") not in AMBIGUOUS_SURNAMES:
                found.update(self.lookup(word))
        return sorted(found)


def find_party(question: str) -> str | None:
    """The party named in the question, if exactly one is named; otherwise None."""
    named = [party for party, pattern in PARTY_PATTERNS.items() if re.search(pattern, question)]
    return named[0] if len(named) == 1 else None


def detect_filters(question: str, speaker_index: SpeakerIndex | None = None) -> dict:
    """Filters found in the question: {"speakers": [...], "party": str | None}.
    A detected speaker replaces the party filter (the party is then the topic)."""
    speakers = speaker_index.find(question) if speaker_index else []
    party = None if speakers else find_party(question)
    return {"speakers": speakers, "party": party}
