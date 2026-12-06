"""Run the queries in sql/checks.sql or sql/analysis.sql and print the results.

Run with:
  python -m parlamint_rag.sql_report checks              # data-quality checks
  python -m parlamint_rag.sql_report analysis            # analyses
  python -m parlamint_rag.sql_report checks --only C2    # a single query

File format: each query starts with a line "-- name: <ID> <title>", followed by comment
lines (the task) and the SQL. A block that has no SQL yet is reported as TODO.

Checks follow one rule: a check returns the rows that break it, so 0 rows = PASS.
The database is opened read-only, so a query cannot change the data.
"""

import argparse
import re
import sys
from pathlib import Path

import duckdb
import pandas as pd

from parlamint_rag import config

SQL_DIR = config.ROOT / "sql"
NAME_RE = re.compile(r"^--\s*name:\s*(\S+)\s*(.*)$")
MAX_ROWS = 15


def parse_blocks(path: Path) -> list[dict]:
    """Split a SQL file into blocks {"id", "title", "sql"} at the "-- name:" lines.
    Lines before the first "-- name:" line are the file header and are skipped."""
    blocks = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = NAME_RE.match(line)
        if match:
            blocks.append({"id": match.group(1), "title": match.group(2).strip(), "lines": []})
        elif blocks:
            blocks[-1]["lines"].append(line)
    for block in blocks:
        block["sql"] = "\n".join(block.pop("lines")).strip()
    return blocks


def has_sql(sql: str) -> bool:
    """True if the block contains at least one line that is neither empty nor a comment."""
    return any(line.strip() and not line.strip().startswith("--") for line in sql.splitlines())


def run_block(con: duckdb.DuckDBPyConnection, block: dict, is_check: bool) -> str:
    """Run one block, print its result and return the status:
    TODO, ERROR, PASS or FAIL for checks, OK for analyses."""
    print(f"\n=== {block['id']}  {block['title']}")
    if not has_sql(block["sql"]):
        print("    TODO: no query yet")
        return "TODO"
    try:
        relation = con.sql(block["sql"])
    except duckdb.Error as error:
        print(f"    ERROR: {error}")
        return "ERROR"
    # Statements like SET return no table
    if relation is None:
        print("    (no result table, only SELECT queries show results)")
        return "OK"

    df = relation.df()
    # sum() of integers arrives as float in pandas (DuckDB's HUGEINT): show 479302, not 479302.0
    for col in df.select_dtypes("float").columns:
        if df[col].dropna().mod(1).eq(0).all():
            df[col] = df[col].astype("Int64")
    if is_check:
        if df.empty:
            print("    PASS (0 rows)")
            return "PASS"
        print(f"    FAIL ({len(df)} rows break the rule, first {min(len(df), MAX_ROWS)}):")
    else:
        print(f"    {len(df)} rows" + (f", first {MAX_ROWS}:" if len(df) > MAX_ROWS else ":"))
    print(df.head(MAX_ROWS).to_string(index=False))
    return "FAIL" if is_check else "OK"


def main() -> None:
    """Parse the arguments, run the selected queries and print a summary."""
    # Party names contain umlauts: print UTF-8 even where the console default is cp1252
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("file", choices=["checks", "analysis"], help="which SQL file to run")
    parser.add_argument("--only", help="run only the query with this ID, e.g. C2")
    args = parser.parse_args()

    blocks = parse_blocks(SQL_DIR / f"{args.file}.sql")
    if args.only:
        blocks = [b for b in blocks if b["id"].lower() == args.only.lower()]
        if not blocks:
            sys.exit(f"No query with ID {args.only} in {args.file}.sql")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.max_colwidth", 60)

    with duckdb.connect(str(config.DUCKDB_PATH), read_only=True) as con:
        statuses = [run_block(con, block, is_check=args.file == "checks") for block in blocks]

    counts = {s: statuses.count(s) for s in dict.fromkeys(statuses)}
    print("\nSummary: " + ", ".join(f"{n} {s}" for s, n in counts.items()))
    # A failing check or a broken query gives exit code 1, e.g. for an automatic pipeline
    if "FAIL" in statuses or "ERROR" in statuses:
        sys.exit(1)


if __name__ == "__main__":
    main()
