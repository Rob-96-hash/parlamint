-- Data-quality checks on the DuckDB model.
--
-- Build the database:  python -m parlamint_rag.db
-- Run the checks:      python -m parlamint_rag.sql_report checks   (or --only C2)
--
-- Rule: every check returns the rows that BREAK it, so 0 rows = PASS.
--
-- Tables (see src/parlamint_rag/db.py):
--   speakers      (speaker_id, name, gender, birth_year)
--   speeches      (speech_id, date, year, term, sitting, subcorpus, speaker_id, speaker_name,
--                  role, is_minister, party, party_status, orientation, word_count)
--   speech_texts  (speech_id, text)
--   chunks        (chunk_id, speech_id, chunk_index, n_chunks, word_count, text)
--
-- Duplicate ids and orphan rows are already rejected by the primary and foreign keys
-- when the database is built. The checks below test rules that constraints cannot express.


-- name: C0 Every speech has a text (example)
-- Task: find speeches without a row in speech_texts.
-- Technique: anti join, i.e. LEFT JOIN and keep the rows where the right side is NULL.
SELECT s.speech_id
FROM speeches AS s
LEFT JOIN speech_texts AS t USING (speech_id)
WHERE t.speech_id IS NULL;


-- name: C1 Plausible speaker ages
-- Task: return the speeches where the speaker was younger than 18 or older than 90 in
-- the year of the speech. Show speech_id, the speaker's name, birth_year and the age.
-- Speakers without a birth year cannot be checked; leave them out.
-- Technique: JOIN speakers, compute the age, filter with WHERE.
select s.speech_id, sp.name, sp.birth_year, s.year - sp.birth_year as age
from speeches s
join speakers sp on sp.speaker_id = s.speaker_id
where s.year - sp.birth_year > 90 or s.year - sp.birth_year < 18
-- name: C2 Every speech is split into chunks without gaps
-- Task: the chunk_index values of a speech must be exactly 0, 1, ..., n_chunks - 1.
-- Return the speeches where this is not true, including speeches without any chunk.
-- Technique: LEFT JOIN from speeches to chunks, GROUP BY speech, then HAVING with
-- count(...), min(chunk_index), max(chunk_index) compared with n_chunks.
-- Tip: count(*) counts a speech without chunks as 1, count(c.chunk_id) as 0.
select s.speech_id, count(c.chunk_index) as n_found,
min(c.chunk_index) as first_index,
max(c.chunk_index) as last_index,
any_value(c.n_chunks) as n_expected
from speeches s
left join chunks c on c.speech_id = s.speech_id
group by s.speech_id
Having n_found != n_expected or first_index != 0 or last_index != n_expected -1 or n_found = 0;

-- name: C3 Chunk word counts add up to the speech
-- Task: consecutive chunks of a speech overlap by 50 words (config.CHUNK_OVERLAP),
-- so for every speech:
--     sum of its chunk word counts = speech word count + 50 * (number of chunks - 1)
-- Return the speeches where this equation does not hold.
-- Technique: aggregate the chunks per speech in a CTE (WITH per_speech AS (...)),
-- then join the CTE to speeches.
With per_speech as (
    select speech_id, sum(word_count) as total_words, count(*) as n
    from chunks 
    group by speech_id
)
select s.speech_id, s.word_count, p.total_words, p.n
from speeches s
join per_speech p on p.speech_id = s.speech_id
where p.total_words != s.word_count + 50 * (p.n - 1)

-- name: C4 One speaker, one name
-- Task: return every speaker_id that appears with more than one speaker_name in
-- speeches, together with the list of names (list(DISTINCT ...) or string_agg).
-- This check is EXPECTED TO FAIL at first. Find out why. Is it a data error or a
-- real-world case? If it is real, record it as a documented exception in the query,
-- so that the check passes again but would still catch any new case.
-- Finding: PAD_05647 is listed as "Vorderwinkler, Petra" until June 2022 and as
-- "Tanzler, Petra" from July 2022, with the same party, gender and birth year. This is a
-- name change, not a data error, so it is a documented exception.
SELECT speaker_id, list(DISTINCT speaker_name) AS names
FROM speeches
WHERE speaker_id NOT IN ('PAD_05647')  -- known name change
GROUP BY speaker_id
HAVING count(DISTINCT speaker_name) > 1;


-- name: C5 A party is never coalition and opposition on the same day
-- Task: return every (date, party) for which more than one distinct party_status
-- occurs. NULL values do not count as a status.
-- Technique: GROUP BY with HAVING count(DISTINCT ...).
-- count(DISTINCT ...) ignores NULL, so speeches without a status do not count.
SELECT date, party, list(DISTINCT party_status) AS statuses
FROM speeches
GROUP BY date, party
HAVING count(DISTINCT party_status) > 1;


-- name: C6 The COVID subcorpus is a date cut, not a topic
-- Task: ParlaMint labels each speech as 'Reference', 'COVID' or 'COVID,War'. Show that
-- the COVID label depends only on the date: return the speeches labelled 'Reference'
-- that are dated on or after the first COVID-labelled speech, and the COVID-labelled
-- speeches dated before it.
-- Technique: the first COVID date as a scalar subquery (SELECT min(...) ...) or a CTE.
-- Tip: subcorpus LIKE 'COVID%' matches both COVID labels.
WITH first_covid AS (
    SELECT min(date) AS first_date
    FROM speeches
    WHERE subcorpus LIKE 'COVID%'
)
SELECT s.speech_id, s.date, s.subcorpus
FROM speeches AS s
CROSS JOIN first_covid AS f  -- one row, so every speech gets the same first_date
WHERE (s.subcorpus = 'Reference' AND s.date >= f.first_date)
   OR (s.subcorpus LIKE 'COVID%' AND s.date < f.first_date);


-- name: C7 No party speaks while it is not in parliament
-- Task: the Greens (party 'Grüne') failed the 4 % threshold in 2017 and returned to the
-- Nationalrat on 2019-10-23. Return the speeches labelled 'Grüne' before that date:
-- speaker_name, first and last date, number of speeches.
-- This check is EXPECTED TO FAIL. Who is it, and what could have gone wrong in the
-- metadata? (Look at the same speaker's other speeches.) What would you do about it?
-- Finding: Efgani Dönmez (PAD_47067) entered the Nationalrat on the ÖVP list in 2017. His
-- speeches until June 2018 are labelled ÖVP, but from September 2018, when he sat without
-- a parliamentary group, ParlaMint labels 32 speeches 'Grüne'. This is a metadata error.
-- It is documented here and in the README, not corrected: the source data stays as it is,
-- and a correction would change the party filter of indexed chunks.
SELECT speaker_name, min(date) AS first_date, max(date) AS last_date, count(*) AS speeches
FROM speeches
WHERE party = 'Grüne'
  AND date < DATE '2019-10-23'
  AND speaker_id NOT IN ('PAD_47067')  -- known metadata error
GROUP BY speaker_name;
