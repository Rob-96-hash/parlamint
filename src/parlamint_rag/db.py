"""Build the DuckDB data model from the Parquet files written by etl.py and chunks.py.

Run with:  python -m parlamint_rag.db

Four tables, each with one row per ...:
  speakers      speaker: id, current name, gender, birth year
  speeches      speech: date, sitting, speaker, party and status at that time, length
  speech_texts  speech: the cleaned full text (kept apart, so metadata queries stay small)
  chunks        chunk: position in its speech, word count, text

Party belongs to the speech, not to the speaker, because people change parties. Primary
and foreign keys are declared, so DuckDB itself rejects duplicate ids and orphan rows at
load time. sql/checks.sql tests the rules that constraints cannot express.
"""

import duckdb

from parlamint_rag import config

SCHEMA = """
CREATE TABLE speakers (
    speaker_id   VARCHAR PRIMARY KEY,
    name         VARCHAR NOT NULL,  -- most recent name (a name can change, e.g. after marriage)
    gender       VARCHAR NOT NULL CHECK (gender IN ('F', 'M')),
    birth_year   INTEGER            -- NULL for five speakers
);

CREATE TABLE speeches (
    speech_id    VARCHAR PRIMARY KEY,
    date         DATE NOT NULL,
    year         INTEGER NOT NULL,
    term         VARCHAR NOT NULL,  -- legislative period, XXVI or XXVII
    sitting      INTEGER NOT NULL,  -- sitting number within the term
    subcorpus    VARCHAR NOT NULL,  -- ParlaMint label: Reference, COVID or COVID,War
    speaker_id   VARCHAR NOT NULL REFERENCES speakers (speaker_id),
    speaker_name VARCHAR NOT NULL,  -- name as given in the transcript of that day
    role         VARCHAR NOT NULL,  -- Regular or Guest
    is_minister  BOOLEAN NOT NULL,
    party        VARCHAR,           -- NULL: no party in the metadata (mostly ministers)
    party_status VARCHAR,           -- Coalition or Opposition, NULL when ParlaMint leaves it out
    orientation  VARCHAR,
    word_count   INTEGER NOT NULL
);

CREATE TABLE speech_texts (
    speech_id    VARCHAR PRIMARY KEY REFERENCES speeches (speech_id),
    text         VARCHAR NOT NULL
);

CREATE TABLE chunks (
    chunk_id     VARCHAR PRIMARY KEY,
    speech_id    VARCHAR NOT NULL REFERENCES speeches (speech_id),
    chunk_index  INTEGER NOT NULL,  -- position in the speech, starting at 0
    n_chunks     INTEGER NOT NULL,  -- number of chunks of this speech
    word_count   INTEGER NOT NULL,
    text         VARCHAR NOT NULL
);
"""


def check_speaker_attributes(con: duckdb.DuckDBPyConnection, speeches: str) -> None:
    """Gender and birth year must be the same in every speech of a speaker, because the
    speakers table keeps only one value per speaker."""
    conflicts = con.sql(f"""
        SELECT speaker_id
        FROM read_parquet('{speeches}')
        GROUP BY speaker_id
        HAVING count(DISTINCT gender) > 1 OR count(DISTINCT birth_year) > 1
    """).fetchall()
    assert not conflicts, f"speakers with conflicting gender or birth year: {conflicts}"


def build() -> None:
    """Create the database from scratch and load the four tables."""
    speeches = config.SPEECHES_PARQUET.as_posix()
    chunks = config.CHUNKS_PARQUET.as_posix()
    # Start from an empty file, so the schema is always the one defined above
    for path in (config.DUCKDB_PATH, config.DUCKDB_PATH.with_suffix(".duckdb.wal")):
        path.unlink(missing_ok=True)

    with duckdb.connect(str(config.DUCKDB_PATH)) as con:
        check_speaker_attributes(con, speeches)
        con.execute(SCHEMA)
        # Referenced tables first, so the foreign keys can be checked row by row
        con.execute(f"""
            INSERT INTO speakers
            SELECT speaker_id,
                   arg_max(speaker, date) AS name,  -- the name of the latest speech
                   any_value(gender),
                   any_value(birth_year)
            FROM read_parquet('{speeches}')
            GROUP BY speaker_id
        """)
        con.execute(f"""
            INSERT INTO speeches
            SELECT speech_id, date::DATE, year, term, sitting, subcorpus,
                   speaker_id, speaker, role, is_minister,
                   party, party_status, orientation, word_count
            FROM read_parquet('{speeches}')
        """)
        con.execute(f"INSERT INTO speech_texts SELECT speech_id, text FROM read_parquet('{speeches}')")
        con.execute(f"""
            INSERT INTO chunks
            SELECT chunk_id, speech_id, chunk_index, n_chunks, word_count, text
            FROM read_parquet('{chunks}')
        """)

        for table in ("speakers", "speeches", "speech_texts", "chunks"):
            n = con.sql(f"SELECT count(*) FROM {table}").fetchall()[0][0]
            print(f"[db] {table:<13} {n:>7,} rows")
    print(f"[db] -> {config.DUCKDB_PATH}")


if __name__ == "__main__":
    build()
