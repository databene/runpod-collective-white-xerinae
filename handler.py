"""
RunPod serverless handler for I2V (image-to-video), Milestone 2: real generation.

Contract with the API (src/jobs.js):
  input  = { jobId, inputRef, preset }   preset in {"preview", "final"}
  output = { outputRef, gpuMs, costUsd } posted back by the driver;
           { "error", "jobId" } on any failure so the driver refunds credits.

Cold starts: weights load once per worker instance (module-level cache), so
scaling to zero is fine and warm instances skip the load entirely.
"""

import os
import time

# Billed GPU rate in USD per second (set per pod type via env).
GPU_USD_PER_SECOND = float(os.environ.get("GPU_USD_PER_SECOND", "0.00069"))  # ~RTX 4090 spot

# Model registry: env-tunable weight ids, each backed by a loader in i2v_models.
# "ltx" is the fast preview engine; "wan22" the sellable-quality final engine.
MODELS = {
    "ltx": {
        "loader": "ltx",
        "env": "LTX_MODEL_ID",
        "default_id": "Lightricks/LTX-Video",
    },
    "wan22": {
        "loader": "wan",
        "env": "WAN_MODEL_ID",
        "default_id": "Wan-AI/Wan2.2-TI2V-5B",
    },
}

# Preset -> generation params. "preview" is the cheap teaser (few steps, low
# res, LTX); "final" is the quality tier on Wan2.2. A job may override the
# model (e.g. force "ltx" when wan22 weights are unavailable).
PRESETS = {
    "preview": {"steps": 8, "resolution": 480, "seconds": 3, "model": "ltx"},
    "final": {"steps": 30, "resolution": 720, "seconds": 5, "model": "wan22"},
}

_models = {}


def load_model(name: str):
    """Load a model's weights once per instance. Called at warmup."""
    if name not in MODELS:
        raise ValueError(f"unknown model: {name}")
    if name not in _models:
        import i2v_models

        spec = MODELS[name]
        loader = getattr(i2v_models, f"load_{spec['loader']}")
        _models[name] = loader(os.environ.get(spec["env"], spec["default_id"]))
    return _models[name]


def generate_video(input_ref: str, preset: str, model: str = None) -> dict:
    """One generation. Returns the raw result; the handler wraps timing/cost."""
    params = PRESETS[preset]
    model_name = model or params["model"]
    start = time.monotonic()
    if os.environ.get("I2V_SIMULATED") == "1":
        # Plumbing mode: no weights in the image, fake the output so the full
        # chain (API -> RunPod -> result -> refund-on-error) stays exercisable.
        output_ref = f"sim://{MODELS[model_name]['loader']}:{preset}:{input_ref}"
    else:
        loaded = load_model(model_name)
        video_bytes = loaded.generate(
            image=input_ref,  # signed URL, data URI or local path
            steps=params["steps"],
            height=params["resolution"],
            seconds=params["seconds"],
        )
        import output

        output_ref = output.package_output(video_bytes)
    gpu_ms = max(1, int((time.monotonic() - start) * 1000))
    return {
        "outputRef": output_ref,
        "gpuMs": gpu_ms,
        "costUsd": round(gpu_ms / 1000 * GPU_USD_PER_SECOND, 6),
    }


def handler(event):
    """RunPod serverless entrypoint."""
    payload = event.get("input", {})
    job_id = payload.get("jobId")
    try:
        # Validation failures use the same error contract as generation
        # failures, so the API driver refunds the job's credits either way.
        preset = payload.get("preset", "preview")
        if preset not in PRESETS:
            raise ValueError(f"unknown preset: {preset}")
        model = payload.get("model")
        if model is not None and model not in MODELS:
            raise ValueError(f"unknown model: {model}")
        return generate_video(payload["inputRef"], preset, model)
    except Exception as exc:  # bad input, timeout, OOM -> fail path
        return {"error": f"{type(exc).__name__}: {exc}", "jobId": job_id}


# Explicit warmup when the pod starts (runpod serverless calls this on boot).
if os.environ.get("RUNPOD_WARMUP") == "1":
    try:
        for _name in {p["model"] for p in PRESETS.values()}:
            load_model(_name)
    except Exception as _warmup_exc:  # weights unreachable at boot: jobs that
        # need them fail individually through the error contract (refund).
        print(f"warmup skipped: {_warmup_exc}")
