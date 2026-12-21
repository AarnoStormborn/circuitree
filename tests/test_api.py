"""End-to-end tests of the API on small real models.

Uses DistilGPT-2 (6 layers, shares GPT-2's tokenizer, so the built-in examples work)
and TinyStories 2-layer, to check that visitors on different models stay separate.
Assertions are about properties that must hold for any model, not exact numbers.
"""

import json

import pytest
from fastapi.testclient import TestClient

from circuitree import model as M
from circuitree.server import PRESETS, app

MODEL = "distilgpt2"
OTHER = "tinystories-2l"
IOI = next(p for p in PRESETS if p["id"] == "ioi")


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c


def call(client, path, body=None, **params):
    """Analyses stream keep-alive spaces before the JSON; parse the whole body."""
    if body is None:
        res = client.get(path, params=params)
    else:
        res = client.post(path, json=body)
    assert res.status_code == 200, res.text
    return json.loads(res.text)


def test_page_and_assets(client):
    assert client.get("/").status_code == 200
    for asset in ("app.js", "style.css", "themes.css"):
        assert client.get(f"/static/{asset}").status_code == 200


def test_info_lists_models_and_presets(client):
    info = call(client, "/api/info", model=MODEL)
    assert info["model"]["id"] == MODEL
    assert info["model"]["n_layers"] == 6
    assert {m["id"] for m in info["models"]} == set(M.MODELS_BY_ID)
    ioi = next(p for p in info["presets"] if p["id"] == "ioi")
    assert ioi["issues"] == []  # same tokenizer as GPT-2, so the example fits


def test_each_request_uses_its_own_model(client):
    a = call(client, "/api/inspect", {"prompt": "Once upon a time", "model": MODEL})
    b = call(client, "/api/inspect", {"prompt": "Once upon a time", "model": OTHER})
    a2 = call(client, "/api/inspect", {"prompt": "Once upon a time", "model": MODEL})
    assert len(a["attention"]) == 6
    assert len(b["attention"]) == 2
    assert a2 == a  # switching back gives identical results


def test_inspect_shapes(client):
    d = call(client, "/api/inspect", {"prompt": "The cat sat on the", "model": MODEL})
    n = len(d["tokens"])
    assert len(d["logit_lens"]) == 7 == len(d["lens_labels"])  # embed + 6 layers
    assert all(len(row) == n for row in d["logit_lens"])
    pattern = d["attention"][0][0]
    assert len(pattern) == n
    for q, row in enumerate(pattern):  # causal and normalized
        assert sum(row) == pytest.approx(1, abs=0.01)
        assert all(v == 0 for v in row[q + 1 :])


def test_atlas_scores(client):
    d = call(client, "/api/atlas", model=MODEL)
    for scores in d.values():
        assert len(scores) == 6 and all(len(r) == 12 for r in scores)
        assert all(-0.01 <= v <= 1.01 for r in scores for v in r)


def test_attribution(client):
    d = call(
        client,
        "/api/attribution",
        {"prompt": IOI["clean"], "answer": IOI["answer"], "wrong": IOI["wrong"], "model": MODEL},
    )
    assert len(d["dla_heads"]) == 6 and len(d["knockout"][0]) == 12
    assert d["top"]


def test_patching_residual_at_layer_zero(client):
    """At layer 0 the residual stream is just the token embedding. Patching the one
    position where the prompts differ makes the run identical to the clean one
    (score 1), and patching any other position changes nothing (score 0)."""
    d = call(
        client,
        "/api/patch",
        {
            "clean": IOI["clean"],
            "corrupted": IOI["corrupted"],
            "answer": IOI["answer"],
            "wrong": IOI["wrong"],
            "model": MODEL,
        },
    )
    diff = [
        i for i, (c, x) in enumerate(zip(d["clean_tokens"], d["corrupted_tokens"], strict=True)) if c != x
    ]
    assert len(diff) == 1
    for p, score in enumerate(d["resid"][0]):
        assert score == pytest.approx(1.0 if p in diff else 0.0, abs=0.01)
    assert len(d["heads"]) == 6


def test_ablating_nothing_changes_nothing(client):
    d = call(
        client,
        "/api/ablate",
        {"prompt": IOI["clean"], "heads": [], "answer": IOI["answer"], "wrong": IOI["wrong"], "model": MODEL},
    )
    assert d["diff_before"] == d["diff_after"]
    d = call(
        client,
        "/api/ablate",
        {"prompt": IOI["clean"], "heads": [[0, 0], [1, 3]], "mode": "mean", "model": MODEL},
    )
    assert d["before"] != d["after"]


@pytest.mark.parametrize(
    "path,body",
    [
        ("/api/inspect", {"prompt": "hi", "model": "no-such-model"}),
        ("/api/attribution", {"prompt": "hi", "answer": " Maryland is", "wrong": " x", "model": MODEL}),
        ("/api/patch", {"clean": "a b c", "corrupted": "a b", "answer": " a", "wrong": " b", "model": MODEL}),
    ],
)
def test_errors_are_reported(client, path, body):
    d = call(client, path, body)
    assert d["error"] == 400 and d["detail"]
