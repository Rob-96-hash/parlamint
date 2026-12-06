-- Analyses on the DuckDB model.
--
-- Build the database:  python -m parlamint_rag.db
-- Run the analyses:    python -m parlamint_rag.sql_report analysis   (or --only A2)
--
-- Tables: see the header of sql/checks.sql.
--
-- DuckDB 2.0 notes:
--   * GROUP BY ALL does not work together with window functions or QUALIFY.
--     Write out the GROUP BY columns in these queries.
--   * MONTH, YEAR etc. are keywords: give such columns a name with AS, e.g. AS month_start.


-- name: A0 Speeches and words per party and year (example)
-- Speeches without a party (mostly ministers without a seat) are shown as '(no party)'.
SELECT
    year,
    coalesce(party, '(no party)') AS party,
    count(*)                      AS speeches,
    sum(word_count)               AS words
FROM speeches
GROUP BY ALL
ORDER BY year, words DESC;


-- name: A1 Share of speaking time per party and year
-- Task: for each year, every party's share of all words spoken in that year, in
-- percent, rounded to one decimal. The shares of one year must add up to 100.
-- Technique: window function over the grouped result:
--     sum(word_count) / sum(sum(word_count)) OVER (PARTITION BY year)
-- Question: in which year do the Greens jump, and why?
-- Finding: from 3 % in 2019 to 18 % in 2020. They returned to parliament in October 2019.
-- (GROUP BY ALL does not work with the window function, so the columns are written out.)
SELECT
    year,
    coalesce(party, '(no party)') AS party,
    round(100 * sum(word_count) / sum(sum(word_count)) OVER (PARTITION BY year), 1) AS share_pct
FROM speeches
GROUP BY year, party
ORDER BY year, share_pct DESC;


-- name: A2 Change from the previous year
-- Task: number of speeches per party and year, plus the change in percent compared with
-- the same party's previous year (NULL for a party's first year). Leave out speeches
-- without a party.
-- Technique: count per party and year in a CTE, then
--     lag(speeches) OVER (PARTITION BY party ORDER BY year)
-- Question: almost every party drops sharply in 2019 and 2022. Why? (Hint: look at the
-- first and last date in the data, and at what happened in Austria in 2019.)
-- Finding: 2022 ends on 2022-10-12 in the data, so it is not a full year. In 2019 the
-- government broke up after the Ibiza affair, and the early election in September
-- meant fewer sittings. The drops say more about the calendar than about the parties.
WITH per_year AS (
    SELECT party, year, count(*) AS speeches
    FROM speeches
    WHERE party IS NOT NULL
    GROUP BY party, year
)
SELECT
    party,
    year,
    speeches,
    round(100.0 * (speeches - lag(speeches) OVER w) / lag(speeches) OVER w, 1) AS change_pct
FROM per_year
WINDOW w AS (PARTITION BY party ORDER BY year)
ORDER BY party, year;


-- name: A3 The three most active speakers per party
-- Task: for each party, the 3 speakers with the most speeches: their current name
-- (from speakers), number of speeches and total words. Leave out speeches without party.
-- Technique: ROW_NUMBER() or RANK() OVER (PARTITION BY party ORDER BY count(*) DESC),
-- filtered with QUALIFY (DuckDB) or in an outer query.
-- Question: two parties have a tie for 2nd/3rd place. What do ROW_NUMBER and RANK
-- return in that case, and which one would you report?
-- Finding: FPÖ (Kickl and Wurm, 165 each) and SPÖ (Krainer and Stöger, 135 each) tie.
-- ROW_NUMBER picks one of them arbitrarily, RANK gives both rank 2 and may return 4 rows.
-- RANK is the honest choice here; the words column is shown so a reader sees the tie.
SELECT
    s.party,
    sp.name,
    count(*)          AS speeches,
    sum(s.word_count) AS words,
    rank() OVER (PARTITION BY s.party ORDER BY count(*) DESC) AS rank
FROM speeches AS s
JOIN speakers AS sp ON sp.speaker_id = s.speaker_id
WHERE s.party IS NOT NULL
GROUP BY s.party, sp.name
QUALIFY rank <= 3
ORDER BY s.party, rank, words DESC;


-- name: A4 Women's share of speaking time per party
-- Task: per party, (a) the share of words spoken by women and (b) the share of women
-- among the party's speakers, both in percent. Sort by (a).
-- Technique: JOIN speakers for gender; conditional aggregation with FILTER:
--     sum(word_count) FILTER (WHERE gender = 'F')
--     count(DISTINCT speaker_id) FILTER (WHERE gender = 'F')
-- Question: for one party, (a) and (b) differ by about 15 points. What does that mean?
-- Finding: NEOS. 55 % of its speakers are women, but they speak 40 % of its words: a
-- few men give many and long speeches (Loacker alone gave 322).
SELECT
    coalesce(s.party, '(no party)') AS party,
    round(100.0 * sum(s.word_count) FILTER (WHERE sp.gender = 'F')
          / sum(s.word_count), 1) AS women_words_pct,
    round(100.0 * count(DISTINCT s.speaker_id) FILTER (WHERE sp.gender = 'F')
          / count(DISTINCT s.speaker_id), 1) AS women_speakers_pct
FROM speeches AS s
JOIN speakers AS sp ON sp.speaker_id = s.speaker_id
GROUP BY ALL
ORDER BY women_words_pct DESC;


-- name: A5 Filling in the missing party status
-- Task: party_status is missing for 71 % of the speeches. A party has only one status
-- per day (check C5), so a missing value can be filled from other speeches of the same
-- party on the same day. Return per party: number of speeches, missing before, missing
-- after filling.
-- Technique: window function without ORDER BY; max() ignores NULL values:
--     max(party_status) OVER (PARTITION BY party, date)
-- then count(*) FILTER (WHERE ... IS NULL) before and after.
-- Question: for which parties does it work, and why does it fail for the others?
-- Finding: it works for ÖVP, SPÖ and FPÖ (at most 9 left). NEOS keeps 1,308 gaps, because
-- on most days none of its speeches has a status. JETZT never has one, and the Greens
-- have none before 2020. Filling needs at least one known value per party and day.
WITH filled AS (
    SELECT
        party,
        party_status,
        max(party_status) OVER (PARTITION BY party, date) AS status_filled
    FROM speeches
)
SELECT
    coalesce(party, '(no party)')                      AS party,
    count(*)                                           AS speeches,
    count(*) FILTER (WHERE party_status IS NULL)       AS missing_before,
    count(*) FILTER (WHERE status_filled IS NULL)      AS missing_after
FROM filled
GROUP BY ALL
ORDER BY speeches DESC;


-- name: A6 How often is Corona mentioned, per month?
-- Task: per month, the number of speeches and the share of speeches (percent) whose
-- text mentions corona, covid or pandemie, in any upper or lower case.
-- Technique: JOIN speech_texts; date_trunc('month', date) AS month_start;
--     count(*) FILTER (WHERE regexp_matches(text, '(?i)corona|covid|pandemie'))
-- This query is the starting point of the dashboard.
-- Question: what does the curve show from March 2020 on? What is a weakness of counting
-- keywords instead of reading the speeches?
-- Finding: 0 % until January 2020, then more than half of all speeches in March to May
-- 2020, and still 20 to 45 % in 2022. A mention is not a topic: "seit Corona" in a budget
-- speech counts, and a speech about "Lockdown" or "Impfung" without the keywords does not.
SELECT
    date_trunc('month', s.date) AS month_start,
    count(*)                    AS speeches,
    round(100.0 * count(*) FILTER (WHERE regexp_matches(t.text, '(?i)corona|covid|pandemie'))
          / count(*), 1)        AS corona_pct
FROM speeches AS s
JOIN speech_texts AS t ON t.speech_id = s.speech_id
GROUP BY ALL
ORDER BY month_start;
