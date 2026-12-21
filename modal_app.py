"""Deploy circuitree on Modal.

    MODAL_PROFILE=<your-modal-profile> scripts/deploy.sh

One always-on CPU container serves both the API and the interface. Model weights are
cached in a Modal Volume, so each model downloads only once across restarts.
"""

from pathlib import Path

import modal

ROOT = Path(__file__).parent
HF_CACHE = "/hf-cache"

hf_cache = modal.Volume.from_name("circuitree-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    # CPU-only PyTorch: a fraction of the size of the default CUDA build
    .pip_install("torch==2.16.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("transformer-lens==4.5.0", "transformers==5.23.0", "fastapi==0.168.3")
    .env(
        {
            "HF_HOME": HF_CACHE,
            "TOKENIZERS_PARALLELISM": "false",
            "CIRCUITREE_MAX_LOADED": "1",
            # match the CPU limit below; torch otherwise starts a thread per host core
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
        }
    )
    .add_local_dir(ROOT / "circuitree", remote_path="/root/circuitree")
)

app = modal.App("circuitree", image=image)


@app.function(
    volumes={HF_CACHE: hf_cache},
    min_containers=1,  # always warm: no cold starts for visitors
    max_containers=1,  # one container holds the loaded models; also caps cost
    cpu=(1.0, 4.0),  # 1 core is billed around the clock; 4.0 roughly halves analysis time at 4x the CPU cost
    memory=(2048, 10240),  # one model at a time; Qwen 0.5B peaks near 8 GB while patching
    timeout=600,
)
@modal.concurrent(max_inputs=16)  # requests share the container; model work queues on a lock
@modal.asgi_app()
def web():
    from circuitree import model as M
    from circuitree.server import app as fastapi_app

    # Persist newly downloaded weights to the Volume so restarts don't re-download.
    load = M.load_model

    def load_and_cache(model_id):
        is_new = model_id not in M._loaded
        result = load(model_id)
        if is_new:
            hf_cache.commit()
        return result

    M.load_model = load_and_cache
    M.get_model()  # warm the default model before the first visitor
    return fastapi_app
