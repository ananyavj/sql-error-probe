"""The probe: a small linear model that turns hidden states into a doubt score.

It sees 1,536 numbers (the average hidden state at layer 20 while the language model wrote a
query) and learns one weight for each. A positive weight means "more of this, more doubt".

The weights have an exact solution, so there is no training loop here. Notebook 3 trains the same
kind of model step by step with gradient descent.
"""
import base64
import json
from pathlib import Path

import numpy as np
import torch

DATA = Path(__file__).resolve().parent.parent / "data"
LAYER = 20
WIDTH = 1536
STRENGTH = 3.0      # how strongly large weights are discouraged; chosen on the Spider databases only
MARK_WEIGHT = 5.0   # one mark from the user's own database counts as much as five training answers
MAX_MARKS = 200


def solve_probe(x: torch.Tensor, wrong: torch.Tensor, importance: torch.Tensor) -> torch.Tensor:
    """Ridge regression with a weight per answer. x is (answers, numbers) and already scaled."""
    target = torch.where(wrong, 1.0, -1.0)
    balance = torch.where(wrong, (~wrong).sum() / wrong.sum(), 1.0) * importance
    # With fewer answers than numbers, it is cheaper to solve for one value per answer.
    similarity = x @ x.T / x.shape[1]
    per_answer = torch.linalg.solve(similarity + torch.diag(STRENGTH / balance), target)
    return x.T @ per_answer / x.shape[1]


class Probe:
    def __init__(self, states: torch.Tensor, wrong: torch.Tensor):
        self.states, self.wrong = states, wrong
        self.mean, self.spread = states.mean(0), states.std(0) + 1e-4
        self.scaled = (states - self.mean) / self.spread
        self.base = solve_probe(self.scaled, wrong, torch.ones(len(wrong)))

    @classmethod
    def load(cls) -> "Probe":
        saved = np.load(DATA / "training_states.npz")
        return cls(torch.from_numpy(saved["states"]).float(), torch.from_numpy(saved["wrong"]))

    def adapt(self, marks: list[dict]) -> torch.Tensor:
        """New weights that also learn from answers the user marked. Nothing is stored."""
        marks = marks[-MAX_MARKS:]
        if not marks:
            return self.base
        own = torch.stack([unpack(m["state"]) for m in marks])
        wrong = torch.tensor([bool(m["wrong"]) for m in marks])
        importance = torch.cat([torch.ones(len(self.wrong)), torch.full((len(marks),), MARK_WEIGHT)])
        return solve_probe(torch.cat([self.scaled, (own - self.mean) / self.spread]),
                           torch.cat([self.wrong, wrong]), importance)

    def token_doubt(self, states: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
        """One score per token. Their average is the score of the whole query."""
        return (states.float() - self.mean) / self.spread @ (self.base if weights is None else weights)


def pack(state: torch.Tensor) -> str:
    """A hidden state as text, so the browser can hold it and send it back with a mark."""
    return base64.b64encode(state.float().numpy().astype("<f2").tobytes()).decode()


def unpack(text: str) -> torch.Tensor:
    values = np.frombuffer(base64.b64decode(text, validate=True), dtype="<f2")
    if values.shape != (WIDTH,) or not np.isfinite(values).all():
        raise ValueError("This mark is damaged.")
    return torch.from_numpy(values.astype(np.float32))


class Scale:
    """Says what a score means by comparing it with the fresh test on unseen databases."""

    def __init__(self):
        rows = json.loads((DATA / "bird_answers.json").read_text(encoding="utf-8"))
        rows = [r for r in rows if r["mark"] in ("right", "wrong")]
        self.scores = np.array([r["doubt"] for r in rows])
        self.wrong = np.array([r["mark"] == "wrong" for r in rows])
        self.cuts = np.quantile(self.scores, [1 / 3, 2 / 3])
        right = [w for r in rows if r["mark"] == "right" for w in r["token_doubt"]]
        self.usual = float(np.mean(right))

    def describe(self, score: float) -> dict:
        third = int(np.searchsorted(self.cuts, score, side="right"))
        low, high = [-np.inf, *self.cuts][third], [*self.cuts, np.inf][third]
        group = (self.scores >= low) & (self.scores < high)
        return {"level": ["Low", "Medium", "High"][third], "score": round(float(score), 3),
                "above": round(100 * float((self.scores < score).mean())),
                "wrong": int(self.wrong[group].sum()), "of": int(group.sum())}
