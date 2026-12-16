"""The databases people can ask about: four from FINCH, plus files they attach."""
import csv
import io
import re
import secrets
import sqlite3
import tempfile
import time
from pathlib import Path

MAX_UPLOAD = 20 * 1024 * 1024
KEEP_SECONDS = 3600
UPLOADS = Path(tempfile.gettempdir()) / "sql-error-probe-uploads"
READ_ONLY = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
             getattr(sqlite3, "SQLITE_RECURSIVE", 33)}

DEMO = {
    "financial": {"name": "Bank accounts", "ask": [
        "How many loans are there for each status?", "Which 3 female clients have the largest loans?",
        "What is the average loan amount?"]},
    "debit_card_specializing": {"name": "Fuel cards", "ask": [
        "How many customers pay in euro?", "Which customer spent the most in total?",
        "How many gas stations are in each country?"]},
    "regional_sales": {"name": "Regional sales", "ask": [
        "Which city has the largest population?", "How many stores are there in each state?",
        "Which sales team has the most orders?"]},
    "retail_world": {"name": "Food wholesaler", "ask": [
        "Which category does tofu belong to?", "How many orders did Margaret Peacock place?",
        "What are the five most expensive products?"]},
}


class Problem(ValueError):
    """Something the user can fix. The message is shown on the page."""


def fetch_demo() -> dict[str, Path]:
    from huggingface_hub import hf_hub_download
    return {d: Path(hf_hub_download("domyn/FINCH", f"text2sql-db/text2sql/bird/{d}.sqlite", repo_type="dataset"))
            for d in DEMO}


def connect(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode("utf-8", "replace")
    return con


def schema(path: Path) -> str:
    con = connect(path)
    try:
        return "\n\n".join(r[0] for r in con.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND sql IS NOT NULL AND name NOT LIKE 'sqlite_%'"))
    finally:
        con.close()


def tables(path: Path) -> list[dict]:
    con = connect(path)
    try:
        names = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")]
        quote = lambda n: '"' + n.replace('"', '""') + '"'
        return [{"name": n, "columns": [r[1] for r in con.execute(f"PRAGMA table_info({quote(n)})")]} for n in names]
    finally:
        con.close()


def run(path: Path, sql: str, seconds: float = 8, limit: int = 50) -> dict:
    """Run one query. SQLite itself refuses anything that is not a plain read."""
    con = connect(path)
    con.set_authorizer(lambda action, a, b, *_: sqlite3.SQLITE_OK if action in READ_ONLY and b != "load_extension"
                       else sqlite3.SQLITE_DENY)
    stop = time.monotonic() + seconds
    con.set_progress_handler(lambda: int(time.monotonic() > stop), 10000)
    cell = lambda v: "" if v is None else v if isinstance(v, (int, float)) else str(v)[:200]
    try:
        cursor = con.execute(sql)
        rows = cursor.fetchmany(limit + 1)
        return {"columns": [c[0] for c in cursor.description or []], "rows": [[cell(v) for v in r] for r in rows[:limit]],
                "more": len(rows) > limit, "error": None}
    except (sqlite3.Error, sqlite3.Warning, OverflowError) as e:
        text = str(e)
        if "interrupted" in text:
            text = f"It took longer than {seconds:.0f} seconds, so it was stopped."
        elif "not authorized" in text:
            text = "Only queries that read data are allowed."
        return {"columns": [], "rows": [], "more": False, "error": text}
    finally:
        con.close()


def attach(name: str, data: bytes) -> str:
    """Save an uploaded SQLite or CSV file for an hour and return a private key for it."""
    clear_old()
    if len(data) > MAX_UPLOAD:
        raise Problem("This file is over 20 MB. Please use a smaller one.")
    UPLOADS.mkdir(parents=True, exist_ok=True)
    key = "own-" + secrets.token_hex(16)
    path = UPLOADS / f"{key}.sqlite"
    if data.startswith(b"SQLite format 3\x00"):
        path.write_bytes(data)
    elif name.lower().endswith(".csv"):
        _from_csv(path, name, data)
    else:
        raise Problem("Please choose a SQLite file (.sqlite or .db) or a .csv file.")
    try:
        found = tables(path)
    except sqlite3.Error:
        found = []
    if not found:
        path.unlink(missing_ok=True)
        raise Problem("No tables could be read from this file.")
    return key


def _from_csv(path: Path, name: str, data: bytes):
    rows = list(csv.reader(io.StringIO(data.decode("utf-8-sig", "replace"))))
    rows = [r for r in rows if any(c.strip() for c in r)]
    if len(rows) < 2:
        raise Problem("This CSV needs a row of column names and at least one row of data.")
    tidy = lambda s, spare: re.sub(r"\W+", "_", s.strip()).strip("_") or spare
    columns, seen = [], set()
    for i, c in enumerate(rows[0]):
        c = tidy(c, f"column_{i + 1}")
        while c.lower() in seen:
            c += "_2"
        seen.add(c.lower())
        columns.append(c)
    body = [(r + [""] * len(columns))[:len(columns)] for r in rows[1:]]

    def kind(i):
        values = [r[i].strip() for r in body if r[i].strip()]
        # "007" is a code, not the number 7
        if not values or any(re.match(r"-?0\d", v) for v in values):
            return "TEXT"
        for sql, pattern in (("INTEGER", r"-?\d{1,18}"), ("REAL", r"-?\d*\.?\d+([eE][-+]?\d+)?")):
            if all(re.fullmatch(pattern, v) for v in values):
                return sql
        return "TEXT"
    table = tidy(Path(name).stem, "data")
    con = sqlite3.connect(path)
    with con:
        con.execute(f'CREATE TABLE "{table}" (' + ", ".join(f'"{c}" {kind(i)}' for i, c in enumerate(columns)) + ")")
        con.executemany(f'INSERT INTO "{table}" VALUES ({",".join("?" * len(columns))})',
                        ([v.strip() or None for v in r] for r in body))
    con.close()


def clear_old():
    if UPLOADS.exists():
        for p in UPLOADS.glob("own-*.sqlite"):
            if time.time() - p.stat().st_mtime > KEEP_SECONDS:
                p.unlink(missing_ok=True)


def locate(key: str, demo: dict[str, Path]) -> Path:
    if key in demo:
        return demo[key]
    path = UPLOADS / f"{key}.sqlite"
    if re.fullmatch(r"own-[0-9a-f]{32}", key) and path.exists():
        return path
    raise Problem("This file is no longer here. Attached files are deleted after an hour. Please attach it again.")
