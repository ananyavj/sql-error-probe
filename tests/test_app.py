import numpy as np
import pytest
import sqlite3
import time
import torch

from probe import databases as db
from probe.model import WIDTH, Probe, Scale, pack, unpack
from probe.reader import clean_sql


@pytest.fixture(scope="session")
def probe():
    return Probe.load()


@pytest.fixture
def bank(tmp_path):
    path = tmp_path / "bank.sqlite"
    con = sqlite3.connect(path)
    con.executescript("CREATE TABLE client (id INTEGER PRIMARY KEY, city TEXT); INSERT INTO client VALUES (1,'Pune'),(2,'Delhi'),(3,NULL);")
    con.close()
    return path


def test_average_of_token_scores_is_the_query_score(probe):
    tokens = probe.states[:7]
    assert probe.token_doubt(tokens).mean().item() == pytest.approx(probe.token_doubt(tokens.mean(0)).item(), abs=1e-4)


def test_marks_move_the_score_the_right_way(probe):
    state = probe.states[0] * 0.5 + probe.states[1] * 0.5
    before = probe.token_doubt(state).item()
    after = lambda wrong: probe.token_doubt(state, probe.adapt([{"state": pack(state), "wrong": wrong}] * 5)).item()
    assert after(False) < before < after(True) or after(False) < after(True)
    assert torch.equal(probe.adapt([]), probe.base)


def test_state_survives_the_trip_to_the_browser(probe):
    assert torch.allclose(unpack(pack(probe.states[3])), probe.states[3], atol=1e-2, rtol=1e-3)


@pytest.mark.parametrize("bad", ["", "!!!", "AAAA", pack(torch.full((WIDTH,), float("nan")))])
def test_damaged_marks_are_refused(bad):
    with pytest.raises(ValueError):
        unpack(bad)


def test_scale_matches_the_fresh_test():
    scale = Scale()
    levels = [scale.describe(x) for x in (-5, float(scale.cuts.mean()), 5)]
    assert [x["level"] for x in levels] == ["Low", "Medium", "High"]
    assert sum(x["of"] for x in levels) == 214 and sum(x["wrong"] for x in levels) == 140


@pytest.mark.parametrize("sql", ["DELETE FROM client", "DROP TABLE client", "ATTACH 'x' AS y", "PRAGMA table_info(client)",
                                 "INSERT INTO client VALUES (9,'x')", "CREATE TABLE a (b)"])
def test_only_reading_is_allowed(bank, sql):
    assert db.run(bank, sql)["error"]
    assert db.run(bank, "SELECT COUNT(*) FROM client")["rows"] == [[3]]


def test_slow_queries_are_stopped(bank):
    start = time.time()
    out = db.run(bank, "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n) SELECT COUNT(*) FROM n", seconds=0.5)
    assert "longer than" in out["error"] and time.time() - start < 5


def test_rows_are_limited(bank):
    out = db.run(bank, "SELECT id, city FROM client ORDER BY id", limit=2)
    assert out["rows"] == [[1, "Pune"], [2, "Delhi"]] and out["more"]


def test_csv_keeps_codes_and_numbers_apart(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "UPLOADS", tmp_path / "up")
    key = db.attach("my people.csv", b"code,City,City,Balance\n007,Pune,a,1.5\n012,Delhi,b,\n")
    path = db.locate(key, {})
    assert db.run(path, "SELECT code, City_2, Balance FROM my_people")["rows"] == [["007", "a", 1.5], ["012", "b", ""]]


@pytest.mark.parametrize("name,data", [("a.txt", b"hello"), ("a.csv", b"only,names\n"), ("a.db", b"SQLite format 3\x00broken"),
                                       ("big.csv", b"x" * (db.MAX_UPLOAD + 1))])
def test_bad_files_get_a_clear_message(tmp_path, monkeypatch, name, data):
    monkeypatch.setattr(db, "UPLOADS", tmp_path / "up")
    with pytest.raises(db.Problem):
        db.attach(name, data)
    assert not list((tmp_path / "up").glob("*"))


@pytest.mark.parametrize("key", ["own-../../etc/passwd", "own-" + "0" * 32, "nothing", "../financial"])
def test_other_files_cannot_be_reached(key):
    with pytest.raises(db.Problem):
        db.locate(key, {})


def test_attached_files_are_deleted_after_an_hour(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "UPLOADS", tmp_path / "up")
    key = db.attach("a.csv", b"a,b\n1,2\n")
    monkeypatch.setattr(db, "KEEP_SECONDS", -1)
    db.clear_old()
    with pytest.raises(db.Problem):
        db.locate(key, {})


def test_clean_sql():
    assert clean_sql("Sure:\n```sql\nSELECT 1\n```") == "SELECT 1" and clean_sql("SELECT 2") == "SELECT 2"


def test_training_data_is_complete(probe):
    assert probe.states.shape == (895, WIDTH) and int(probe.wrong.sum()) == 161 and np.isfinite(probe.base.numpy()).all()
