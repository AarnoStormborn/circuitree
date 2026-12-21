from __future__ import annotations

import asyncio
import json
import os
import traceback
from pathlib import Path

from fastapi import FastAPI
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import model as M

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="circuitree")

# Worked examples. Clean/corrupted pairs have equal token counts so positions line up.
PRESETS = [
    {
        "id": "ioi",
        "name": "Indirect object identification",
        "blurb": "Who receives the drink? The model must copy the name that is NOT repeated. "
        "This is the best-studied circuit (Wang et al., 2022). In GPT-2 small, look for "
        "name-mover heads around L9–L10 and S-inhibition heads around L7–L8.",
        "clean": "When Mary and John went to the store, John gave a drink to",
        "corrupted": "When Mary and John went to the store, Mary gave a drink to",
        "answer": " Mary",
        "wrong": " John",
    },
    {
        "id": "induction",
        "name": "Induction (copying a repeated pattern)",
        "blurb": "A made-up name appears once, then its first half appears again. Induction heads "
        "(L5–L6 in GPT-2 small) look back at what followed last time and copy it.",
        "clean": "Mr Dursley wore a hat. The hat belonged to Mr Durs",
        "corrupted": "Mr Dursby wore a hat. The hat belonged to Mr Durs",
        "answer": "ley",
        "wrong": "by",
    },
    {
        "id": "capital",
        "name": "Factual recall",
        "blurb": "Facts tend to be retrieved by MLP layers early-to-mid network at the subject token, "
        "then moved to the final position by attention. Compare the residual patching map "
        "with the head map.",
        "clean": "The Eiffel Tower is located in the city of",
        "corrupted": "The Colosseum is located in the city of",
        "answer": " Paris",
        "wrong": " Rome",
    },
    {
        "id": "gender",
        "name": "Pronoun agreement",
        "blurb": "Which pronoun comes next depends on a name several tokens back.",
        "clean": "Sarah went to the shop because",
        "corrupted": "David went to the shop because",
        "answer": " she",
        "wrong": " he",
    },
]


class ModelReq(BaseModel):
    id: str


# Every request names the model it is about (each visitor picks their own).
class Base(BaseModel):
    model: str | None = None


class PromptReq(Base):
    prompt: str


class AttribReq(Base):
    prompt: str
    answer: str
    wrong: str


class PatchReq(Base):
    clean: str
    corrupted: str
    answer: str
    wrong: str


class AblateReq(Base):
    prompt: str
    heads: list[tuple[int, int]]
    mode: str = "zero"
    answer: str | None = None
    wrong: str | None = None


def _work(model_id, fn, *args, **kw):
    try:
        with M.using(model_id):
            return jsonable_encoder(fn(*args, **kw))
    except ValueError as e:
        return {"error": 400, "detail": str(e)}
    except Exception as e:  # report instead of dropping the connection
        traceback.print_exc()
        return {"error": 500, "detail": f"Server error: {e}"}


KEEPALIVE_SECONDS = 5


def _call(model_id, fn, *args, **kw):
    """Run model work off the event loop and stream the result.

    Analyses on larger models can take a minute, and some networks and proxies cut
    an HTTP response that stays silent that long. So while the work runs, send a
    space every few seconds, then the JSON. JSON parsers skip leading whitespace,
    so the client just reads the body as usual. Errors arrive as
    {"error": status, "detail": ...}, since the 200 status is already sent."""

    async def body():
        task = asyncio.ensure_future(asyncio.to_thread(_work, model_id, fn, *args, **kw))
        while True:
            try:
                result = await asyncio.wait_for(asyncio.shield(task), KEEPALIVE_SECONDS)
                break
            except TimeoutError:
                yield b" "
        yield json.dumps(result).encode()

    return StreamingResponse(
        body(),
        media_type="application/json",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


def _check_preset(p: dict) -> list[str]:
    """Tokenizers differ between models, so an example can break when switching:
    answers must be single tokens and clean/corrupted must align."""
    issues = []
    for key in ("answer", "wrong"):
        try:
            M.single_token_id(p[key])
        except ValueError as e:
            issues.append(str(e))
    try:
        n_clean, n_corr = M.tokenize(p["clean"]).shape[1], M.tokenize(p["corrupted"]).shape[1]
        if n_clean != n_corr:
            issues.append(
                f"Clean and corrupted prompts tokenize to {n_clean} vs {n_corr} tokens in this model."
            )
    except ValueError as e:
        issues.append(str(e))
    return issues


def _info():
    presets = [{**p, "issues": _check_preset(p)} for p in PRESETS]
    return {"model": M.model_info(), "models": M.MODELS, "presets": presets}


@app.get("/api/info")
def info(model: str | None = None):
    return _call(model, _info)


@app.post("/api/model")
def set_model(r: ModelReq):
    return _call(r.id, _info)


@app.get("/api/atlas")
def atlas(model: str | None = None):
    return _call(model, M.head_atlas)


@app.post("/api/inspect")
def inspect(r: PromptReq):
    return _call(r.model, M.inspect, r.prompt)


@app.post("/api/attribution")
def attribution(r: AttribReq):
    return _call(r.model, M.attribution, r.prompt, r.answer, r.wrong)


@app.post("/api/patch")
def patch(r: PatchReq):
    return _call(r.model, M.patching, r.clean, r.corrupted, r.answer, r.wrong)


@app.post("/api/ablate")
def ablate(r: AblateReq):
    return _call(r.model, M.ablate, r.prompt, r.heads, r.mode, r.answer, r.wrong)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")


def main():
    import uvicorn

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8765"))
    print("Loading GPT-2 small (each model downloads once, on first use)...")
    M.get_model()
    print(f"Open http://{host}:{port}")
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
