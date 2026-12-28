"""Real I2V model loaders (Milestone 2).

Heavy imports (torch, diffusers) are lazy so the handler stays importable,
and the contract tests runnable, on machines without torch or a GPU.
Each loader returns an adapter exposing generate(image, steps, height,
seconds) -> raw mp4 bytes, the interface the handler's real path calls.
"""

import os

DEFAULT_FPS = 24


def _fetch_image(image):
    """inputRef -> PIL.Image (https URL, data URI or local path)."""
    import base64
    import io

    from PIL import Image

    if image.startswith("data:"):
        payload = image.split(",", 1)[1]
        return Image.open(io.BytesIO(base64.b64decode(payload))).convert("RGB")
    if image.startswith("http://") or image.startswith("https://"):
        import requests

        return Image.open(io.BytesIO(requests.get(image, timeout=30).content)).convert("RGB")
    return Image.open(image).convert("RGB")


def _encode_mp4(frames, fps):
    import io

    import imageio

    buf = io.BytesIO()
    imageio.mimsave(buf, frames, fps=fps, codec="libx264", format="mp4")
    return buf.getvalue()


class _DiffusersI2V:
    """Adapter around a diffusers image-to-video pipeline."""

    def __init__(self, pipe, fps, frame_multiple):
        self.pipe = pipe
        self.fps = fps
        self.frame_multiple = frame_multiple  # LTX wants 8k+1 frames, Wan 4k+1

    def generate(self, image, steps, height, seconds):
        pil = _fetch_image(image)
        width = max(256, round(pil.width * height / pil.height / 32) * 32)
        raw_frames = max(2, int(seconds * self.fps))
        num_frames = (raw_frames // self.frame_multiple) * self.frame_multiple + 1
        result = self.pipe(
            prompt=os.environ.get("I2V_PROMPT", "high quality video"),
            image=pil,
            width=width,
            height=height,
            num_inference_steps=steps,
            num_frames=num_frames,
        ).frames[0]
        return _encode_mp4(result, fps=self.fps)


def load_ltx(model_id: str):
    """Preview engine: LTX-Video via diffusers (fast, few steps)."""
    import torch
    from diffusers import LTXImageToVideoPipeline

    pipe = LTXImageToVideoPipeline.from_pretrained(
        model_id, torch_dtype=torch.bfloat16
    ).to("cuda")
    return _DiffusersI2V(pipe, fps=24, frame_multiple=8)


def load_wan(model_id: str):
    """Final engine: Wan2.2-TI2V-5B. DiffusionPipeline resolves the exact
    pipeline class from the checkpoint, so the 5B TI2V variant just works."""
    import torch
    from diffusers import DiffusionPipeline

    pipe = DiffusionPipeline.from_pretrained(
        model_id, torch_dtype=torch.bfloat16
    ).to("cuda")
    return _DiffusersI2V(pipe, fps=24, frame_multiple=4)
