"""Recreates every number in the README from the saved answers: python evaluate.py (about a minute)."""
import json
import random
from pathlib import Path

import numpy as np
import torch

from probe.model import DATA, MARK_WEIGHT, Probe, Scale, solve_probe

ROOT = Path(__file__).resolve().parent
rng = np.random.default_rng(0)


def auc(score, wrong):
    """Chance that a wrong answer gets more doubt than a right one. 0.5 is guessing."""
    a, b = score[wrong], score[~wrong]
    return ((a[:, None] > b).mean() + 0.5 * (a[:, None] == b).mean()) if len(a) and len(b) else np.nan


def inside(score, wrong, db):
    """The same, but only comparing answers about the same database."""
    total = pairs = 0
    for d in np.unique(db):
        m = db == d
        n = wrong[m].sum() * (~wrong[m]).sum()
        if n:
            total, pairs = total + n * auc(score[m], wrong[m]), pairs + n
    return total / pairs


def interval(values):
    return [round(float(v), 3) for v in np.nanquantile(values, [0.025, 0.975])]


def load(name):
    rows = json.loads((DATA / f"{name}_answers.json").read_text(encoding="utf-8"))
    rows = [r for r in rows if r["mark"] in ("right", "wrong")]
    return rows, np.array([r["mark"] == "wrong" for r in rows]), np.array([r["db"] for r in rows])


def fresh_test():
    rows, wrong, db = load("bird")
    scores = {"Asking the model": -np.array([r["says_yes"] for r in rows]),
              "Simple facts": np.array([r["simple_facts"] for r in rows]),
              "Probe": np.array([r["doubt"] for r in rows]),
              "Simple facts + probe": np.array([r["facts_and_probe"] for r in rows])}
    groups = [np.where(db == d)[0] for d in np.unique(db)]
    draws = [np.concatenate([rng.choice(g, len(g)) for g in groups]) for _ in range(2000)]
    out = {"answers": len(rows), "wrong": int(wrong.sum()), "methods": {}, "databases": {}}
    table = {}
    for k, s in scores.items():
        table[k] = np.array([(auc(s[i], wrong[i]), inside(s[i], wrong[i], db[i])) for i in draws])
        out["methods"][k] = {"overall": round(float(auc(s, wrong)), 3), "overall_range": interval(table[k][:, 0]),
                             "inside": round(float(inside(s, wrong, db)), 3), "inside_range": interval(table[k][:, 1])}
    for k in ("Asking the model", "Simple facts"):
        diff = table["Probe"] - table[k]
        out[f"probe minus {k.lower()}"] = {"overall_range": interval(diff[:, 0]), "inside_range": interval(diff[:, 1])}
    share = {d: wrong[db == d].mean() for d in np.unique(db)}
    out["knowing only the database"] = round(float(auc(np.array([share[d] for d in db]), wrong)), 3)
    for d in np.unique(db):
        m = db == d
        out["databases"][str(d)] = {"answers": int(m.sum()), "wrong": round(float(wrong[m].mean()), 3),
                                    "probe": round(float(auc(scores["Probe"][m], wrong[m])), 3)}
    scale = Scale()
    out["thirds"] = [scale.describe(x) for x in (-9, float(scale.cuts.mean()), 9)]
    return out


def learning_from_marks(repeats=25):
    """Pretend a user marks some answers from one Spider database. Does the rest of it improve?"""
    rows, wrong, db = load("spider")
    gold = np.array([r["correct_sql"] for r in rows])     # same correct SQL = the same question reworded
    probe = Probe.load()
    assert np.array_equal(probe.wrong.numpy(), wrong)
    names = [d for d in np.unique(db) if wrong[db == d].sum() >= 7 and len(set(gold[db == d])) >= 20]
    counts, found = (0, 10, 20, 30), {}
    for seed in range(repeats):
        mix = random.Random(seed)
        for d in names:
            here = np.where(db == d)[0]
            kinds = sorted(set(gold[here]))
            mix.shuffle(kinds)
            test_kinds = set(kinds[:len(kinds) // 2])
            test = np.array([i for i in here if gold[i] in test_kinds])
            pool = [i for i in here if gold[i] not in test_kinds]
            mix.shuffle(pool)
            others = np.where(db != d)[0]
            if not 0 < wrong[test].sum() < len(test) or len(pool) < 15:
                continue
            for n in counts:
                train = np.concatenate([others, np.array(pool[:n], dtype=int)])
                weight = torch.ones(len(train))
                weight[len(others):] = MARK_WEIGHT
                w = solve_probe(probe.scaled[train], probe.wrong[train], weight)
                found.setdefault((d, n), []).append(auc((probe.scaled[test] @ w).numpy(), wrong[test]))
    mean = {k: np.mean(v) for k, v in found.items()}
    used = sorted({d for d, _ in mean})
    gain = np.array([mean[d, 30] - mean[d, 0] for d in used])
    return {"databases": len(used), "auc": {str(n): round(float(np.mean([mean[d, n] for d in used])), 3) for n in counts},
            "better in": int((gain > 0).sum()), "gain_at_30": round(float(gain.mean()), 3),
            "gain_range": interval([rng.choice(gain, len(gain)).mean() for _ in range(5000)])}


if __name__ == "__main__":
    result = {"fresh_test": fresh_test(), "learning_from_marks": learning_from_marks()}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "results.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
