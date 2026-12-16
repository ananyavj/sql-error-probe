"""The web app. On Hugging Face it uses the shared GPU; on a laptop it uses whatever is there.

Run it yourself:  python app.py   then open http://localhost:7860
"""
try:
    import spaces                       # must come before torch on Hugging Face
    gpu = spaces.GPU(duration=20)
except ImportError:
    gpu = lambda f: f

import os
from pathlib import Path

import gradio as gr
import torch
from fastapi import File, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from probe import databases
from probe.databases import Problem
from probe.model import Probe, Scale, pack
from probe.reader import Reader, TooLong

WEB = Path(__file__).resolve().parent / "web"
app = gr.Server(title="sql-error-probe", docs_url=None, redoc_url=None)

on_gpu = torch.cuda.is_available() or bool(os.getenv("SPACES_ZERO_GPU"))
reader = Reader("cuda" if on_gpu else "cpu")
demo = databases.fetch_demo()
probe, scale = Probe.load(), Scale()


@gpu
def read(schema, question, own_sql):
    r = reader.read(schema, question, own_sql)
    return r.sql, r.tokens, r.states.numpy(), r.says_yes


@app.api(name="ask", concurrency_limit=1)
def ask(database: str, question: str, own_sql: str, marks: list) -> dict:
    """Write or read SQL, run it, and say how much doubt the probe finds."""
    try:
        question, own_sql = question.strip()[:500], own_sql.strip().rstrip(";")[:3000]
        if not question:
            raise Problem("Please type a question first.")
        path = databases.locate(database, demo)
        weights = probe.adapt(marks)
        sql, tokens, states, says_yes = read(databases.schema(path), question, own_sql or None)
        states = torch.from_numpy(states)
        doubt = probe.token_doubt(states, weights)
        return {"sql": sql, "tokens": tokens, "token_doubt": [round(v, 2) for v in doubt.tolist()],
                "doubt": scale.describe(doubt.mean().item()), "says_yes": round(says_yes, 2),
                "result": databases.run(path, sql), "state": pack(states.mean(0)), "marks_used": len(marks)}
    except (Problem, TooLong, ValueError) as e:
        return {"problem": str(e)}


@app.get("/databases")
def list_databases():
    return [{"key": k, **v, "tables": databases.tables(demo[k])} for k, v in databases.DEMO.items()]


@app.post("/attach")
def attach(file: UploadFile = File(...)):
    try:
        name = Path(file.filename or "data").name
        key = databases.attach(name, file.file.read(databases.MAX_UPLOAD + 1))
        return {"key": key, "name": name, "ask": [], "tables": databases.tables(databases.locate(key, demo))}
    except Problem as e:
        return JSONResponse({"problem": str(e)}, status_code=400)


@app.get("/")
def home():
    return FileResponse(WEB / "index.html")


app.mount("/web", StaticFiles(directory=WEB), name="web")


if __name__ == "__main__":
    app.launch()
