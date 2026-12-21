# circuitree

An explorer for the circuits inside small language models (GPT-2, Pythia, GPT-Neo, TinyStories, Qwen2.5 and more), built on TransformerLens 4 (TransformerBridge in compatibility mode).

## Run locally

```bash
uv run circuitree   # then open http://127.0.0.1:8765
```

- `circuitree/model.py`: the analyses (head atlas, logit lens, direct logit attribution, knockout, activation patching, ablation)
- `circuitree/server.py`: the FastAPI endpoints and example prompts
- `circuitree/static/`: the frontend (plain HTML, CSS and JS)

## Lint and test

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

The tests download two small models (DistilGPT-2 and TinyStories 2-layer) on first run.

## Deploy

The app deploys to [Modal](https://modal.com) as one always-on CPU container (`modal_app.py`). Model weights are cached in a Modal Volume, so each model downloads once.

```bash
MODAL_PROFILE=<your-modal-profile> scripts/deploy.sh
```

The script deploys, then waits until the live app answers and prints its URL. Without `MODAL_PROFILE` it uses `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` from the environment, or your active Modal profile.

To take the app down (stops billing; the weights cache is kept):

```bash
MODAL_PROFILE=<your-modal-profile> uv run modal app stop circuitree
```

Cost: the always-on container is billed around the clock, about $45–50 a month at 1 CPU core before Modal's monthly credit. Settings for cores, memory and container count are at the top of `modal_app.py`.

## CI/CD

`.github/workflows/ci.yml` runs on every pull request and on every push to `main`:

1. **Lint**: ruff (lint and format check) and a syntax check of the frontend JavaScript.
2. **Test**: the pytest suite on CPU.
3. **Deploy**: only on pushes to `main` (merged pull requests), after lint and tests pass. Runs `scripts/deploy.sh` in the `production` environment.

The deploy job needs two repository secrets, from a Modal token created in the workspace to deploy to (Modal settings → API tokens): `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`.
