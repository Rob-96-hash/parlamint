"""Cheap checks of a generated answer: does every sentence cite a source, and is every
number in a source that its sentence cites?

Small models often state the main fact correctly but add details that are not in the
sources (a wrong year, an extra percentage) or cite the wrong source number. Checking
every claim would need a second model (NLI or an LLM judge). Numbers are the most
frequent and most harmful claims in this corpus, and they can be checked with plain
string matching, so this check is fast, deterministic and easy to explain.

Limits: claims in words ("dreimal", "im Sommer") are not checked, and a number that is
in the source but used in the wrong context ("68 million" for the wrong programme) passes.
A flag means "check this sentence", not "this sentence is wrong".
"""

import re

# A number as written in German texts: 7, 2023, 16 000, 13.420, 2,3. Thousands are
# separated by a space, a no-break space or a dot; the decimal separator is a comma.
# Grouped numbers start with 1 to 3 digits, so "2022 250 Millionen" stays two numbers.
NUMBER_RE = re.compile(r"\d{1,3}(?:[ .  ]\d{3}(?!\d))+(?:,\d+)?|\d+(?:,\d+)?")
CITATION_RE = re.compile(r"\[(\d+)\]")
# Sentence end: . ! or ? plus whitespace, but not when a citation follows ("Euro. [2]")
SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+(?!\[)")
# A full stop after these is not a sentence end: ordinal numbers ("am 20. Jänner",
# "die 3. Lesung"), single letters ("z. B.", "d. h.", "u. a.") and common abbreviations.
# "usw." and "etc." are left out on purpose, because they often do end a sentence.
NO_SENTENCE_END_RE = re.compile(
    r"\b(?:\d{1,2}|[^\W\d_]|bzw|ca|Nr|Dr|Mag|Abs|Art|Mio|Mrd|inkl|vgl|Prof|gem|lt|rd|sog)\.$"
)
MONTHS = {"jänner": 1, "januar": 1, "feber": 2, "februar": 2, "märz": 3, "april": 4, "mai": 5,
          "juni": 6, "juli": 7, "august": 8, "september": 9, "oktober": 10, "november": 11,
          "dezember": 12}
# A full date: 2022-01-20 (as in the source headers), 20.01.2022 or 20. Jänner 2022
DATE_RE = re.compile(
    r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"
    r"|\b(\d{1,2})\.\s?(\d{1,2})\.\s?(\d{4})\b"
    rf"|\b(\d{{1,2}})\.\s?({'|'.join(MONTHS)})\s(\d{{4}})\b",
    re.IGNORECASE,
)


def split_sentences(answer: str) -> list[str]:
    """Split an answer into sentences; a citation after the full stop stays with its sentence.
    Full stops after ordinal numbers and abbreviations do not end a sentence."""
    sentences = []
    for part in SENTENCE_END_RE.split(answer.strip()):
        if not part:
            continue
        # The previous piece ended with "20." or "z.": it continues in this piece
        if sentences and NO_SENTENCE_END_RE.search(sentences[-1]):
            sentences[-1] += " " + part
        else:
            sentences.append(part)
    return sentences


def uncited_sentences(answer: str, no_answer: str = "") -> list[str]:
    """Sentences without a source number, although the prompt asks for one in every sentence.
    The fixed no-answer sentence is not a claim and is skipped."""
    return [s for s in split_sentences(answer)
            if not CITATION_RE.search(s) and not (no_answer and no_answer in s)]


def trim_trailing_uncited(answer: str, keep_marker: str = "") -> tuple[str, list[str]]:
    """Remove the uncited sentences after the last sentence that has a citation.

    The small model often closes a cited answer with an uncited summary or explanation,
    and in the evaluation such closing sentences held invented details (q15, q18).
    Uncited sentences before or between cited ones are kept, because there they often
    carry the answer itself (q01). Sentences containing `keep_marker` (the no-answer
    phrase) are kept as well: removing them would turn a cautious answer into a confident
    one (q02). Returns (trimmed answer, removed sentences). An answer without any citation
    is returned unchanged; the app warns about it separately.
    """
    sentences = split_sentences(answer)
    cited = [i for i, s in enumerate(sentences) if CITATION_RE.search(s)]
    if not cited:
        return answer, []
    head, tail = sentences[: cited[-1] + 1], sentences[cited[-1] + 1:]
    # In the tail, keep only no-answer sentences
    kept = [s for s in tail if keep_marker and keep_marker in s]
    removed = [s for s in tail if not (keep_marker and keep_marker in s)]
    if not removed:
        return answer, []
    return " ".join(head + kept), removed


def iso_date(match: re.Match) -> str:
    """The date of a DATE_RE match as YYYY-MM-DD, whichever of the three forms it has."""
    g = match.groups()
    if g[0]:
        year, month, day = g[0], g[1], g[2]
    elif g[3]:
        day, month, year = g[3], g[4], g[5]
    else:
        day, month, year = g[6], MONTHS[g[7].lower()], g[8]
    return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"


def dates(text: str) -> set[str]:
    """All full dates in a text as YYYY-MM-DD ("20. Jänner 2022" -> "2022-01-20")."""
    return {iso_date(m) for m in DATE_RE.finditer(text)}


def numbers(text: str) -> set[str]:
    """All numbers in a text, normalised ("16 000" and "16.000" both become "16000",
    "07" becomes "7")."""
    # Citation markers like [2] are not claims
    text = CITATION_RE.sub(" ", text)
    # Remove the thousands separators: space, dot, no-break space, narrow no-break space
    grouped = (re.sub(r"[ .  ]", "", m) for m in NUMBER_RE.findall(text))
    # Remove leading zeros, but keep the zero of "0,5"
    return {re.sub(r"^0+(?=\d)", "", n) for n in grouped}


def unsupported_numbers(answer: str, sources: dict[int, str], question: str = "",
                        speech_dates: dict[int, str] | None = None) -> list[dict]:
    """Numbers in the answer that do not appear in the sources their sentence cites.

    `sources` maps the source number shown to the model to its chunk text. `speech_dates`
    maps it to the speech date (YYYY-MM-DD), which the model sees in the source header:
    a full date that matches it ("am 20. Jänner 2022") is not flagged. A bare year is still
    checked against the text, so an invented "bis 2020" in a speech from 2020 is caught.
    Returns one dict per problem: {"number", "sentence", "found_in"}. `found_in` lists
    other sources that contain the number: empty means the number is in no source
    (probably invented), otherwise the sentence cites the wrong source. Numbers from the
    question are skipped, because the model may repeat them ("bis 2030").
    """
    speech_dates = speech_dates or {}
    source_numbers = {n: numbers(text) for n, text in sources.items()}
    # Full dates a source supports: dates in its text plus the speech date from its header
    source_dates = {n: dates(text) | ({speech_dates[n]} if n in speech_dates else set())
                    for n, text in sources.items()}
    from_question = numbers(question)
    problems = []
    for sentence in split_sentences(answer):
        cited = {int(n) for n in CITATION_RE.findall(sentence)} & source_numbers.keys()
        # A sentence without a valid citation is checked against all sources
        checked_against = cited or source_numbers.keys()
        allowed = set().union(*(source_numbers[n] for n in checked_against))
        allowed_dates = set().union(*(source_dates[n] for n in checked_against))
        # A supported full date is one claim: remove it before checking the single numbers
        rest = DATE_RE.sub(lambda m: " " if iso_date(m) in allowed_dates else m.group(0), sentence)
        for number in sorted(numbers(rest) - from_question - allowed):
            found_in = [n for n, nums in source_numbers.items() if number in nums]
            problems.append({"number": number, "sentence": sentence, "found_in": found_in})
    return problems
