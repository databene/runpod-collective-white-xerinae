"""
RunPod serverless handler for Wan2.2 I2V (image-to-video).

Contract with the API (src/jobs.js):
  input  = { jobId, inputRef, preset }   preset in {"preview", "final"}
  output = { outputRef, gpuMs, costUsd } posted back by the driver.

Cold starts: the model and its weights load once per worker instance at
import/warmup time (module-level global), so scaling to zero is fine and
subsequent requests on a warm instance skip the load entirely.
"""

import os
import time

# Billed GPU rate in USD per second (set per pod type via env).
GPU_USD_PER_SECOND = float(os.environ.get("GPU_USD_PER_SECOND", "0.00069"))  # ~RTX 4090 spot

# Model registry. "h3" is MiniMax H3 (open-weight I2V, better uncensored
# quality); "wan22" stays as the fallback. Exact weight ids are env-tunable
# until the first real image build confirms them.
MODELS = {
    "wan22": {
        "module": "wan",
        "cls": "WanI2V",
        "env": "WAN_MODEL_ID",
        "default_id": "Wan-AI/Wan2.2-I2V-A14B",
    },
    "h3": {
        "module": "minimax_h3",
        "cls": "H3I2V",
        "env": "H3_MODEL_ID",
        "default_id": "MiniMax/H3-I2V",  # highspeed variant: set H3_MODEL_ID
    },
}

# Preset -> generation params. "preview" is the cheap 2-step teaser
# (fewer steps, low res, fast H3 variant); "final" is the sellable quality
# tier on full H3. A job may override the model with "wan22" as fallback.
PRESETS = {
    "preview": {"steps": 8, "resolution": 480, "seconds": 3, "model": "h3"},
    "final": {"steps": 30, "resolution": 720, "seconds": 5, "model": "h3"},
}

_models = {}


def load_model(name: str):
    """Load a model's weights once per instance. Called at warmup."""
    if name not in MODELS:
        raise ValueError(f"unknown model: {name}")
    if name not in _models:
        spec = MODELS[name]
        module = __import__(spec["module"])
        cls = getattr(module, spec["cls"])
        _models[name] = cls.from_pretrained(
            os.environ.get(spec["env"], spec["default_id"]),
            device_map="cuda",
        )
    return _models[name]


def generate_video(input_ref: str, preset: str, model: str = None) -> dict:
    """One generation. Returns the raw result; the handler wraps timing/cost."""
    params = PRESETS[preset]
    model_name = model or params["model"]
    start = time.monotonic()
    if os.environ.get("I2V_SIMULATED") == "1":
        # Milestone-1 plumbing: no weights in the image, fake the output so the
        # full chain (API -> RunPod -> result -> refund-on-error) is exercisable.
        output_ref = f"sim://{model_name}:{preset}:{input_ref}"
    else:
        loaded = load_model(model_name)
        output_ref = loaded.image_to_video(
            image=input_ref,  # signed URL or local path fetched by the pipeline
            num_inference_steps=params["steps"],
            height=params["resolution"],
            duration_seconds=params["seconds"],
        )
    gpu_ms = int((time.monotonic() - start) * 1000)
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
    for _name in {p["model"] for p in PRESETS.values()}:
        load_model(_name)
