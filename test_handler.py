"""Contract tests for the I2V handler (Milestone 2: real generation path).

RunPod has no local emulator, so we test the handler directly: the same
dict-in/dict-out contract the RunPod worker and the API driver rely on.
"""

import base64

import handler


VIDEO_BYTES = b"\x00\x00\x00 ftypisomfake-mp4-payload"


def test_simulated_preview_contract(monkeypatch):
    """Milestone-1 plumbing stays intact: sim mode returns the sim:// ref."""
    monkeypatch.setenv("I2V_SIMULATED", "1")
    out = handler.handler(
        {"input": {"jobId": "j1", "inputRef": "https://example.com/p.jpg", "preset": "preview"}}
    )
    assert out["outputRef"].startswith("sim://ltx:preview:")
    assert out["gpuMs"] >= 0
    assert out["costUsd"] >= 0


def test_real_path_returns_encoded_video(monkeypatch):
    """With weights 'loaded' (stubbed), the handler packages raw mp4 bytes
    into a self-contained data-URI outputRef and keeps timing/cost fields."""
    monkeypatch.delenv("I2V_SIMULATED", raising=False)

    class StubPipeline:
        def generate(self, image, steps, height, seconds):
            assert steps == handler.PRESETS["preview"]["steps"]
            assert image == "https://example.com/p.jpg"
            return VIDEO_BYTES

    monkeypatch.setattr(handler, "load_model", lambda name: StubPipeline())
    out = handler.handler(
        {"input": {"jobId": "j2", "inputRef": "https://example.com/p.jpg", "preset": "preview"}}
    )
    assert "error" not in out
    expected = "data:video/mp4;base64," + base64.b64encode(VIDEO_BYTES).decode()
    assert out["outputRef"] == expected
    assert out["gpuMs"] >= 0
    assert out["costUsd"] > 0


def test_unknown_preset_fails_with_jobid(monkeypatch):
    """Bad input uses the error contract so the API driver refunds credits."""
    monkeypatch.setenv("I2V_SIMULATED", "1")
    out = handler.handler(
        {"input": {"jobId": "j3", "inputRef": "https://example.com/p.jpg", "preset": "ultra"}}
    )
    assert out["jobId"] == "j3"
    assert out["error"].startswith("ValueError: unknown preset")


def test_registry_maps_presets_to_real_loaders():
    """Every preset resolves to a registry entry backed by i2v_models."""
    import i2v_models

    for preset, params in handler.PRESETS.items():
        spec = handler.MODELS[params["model"]]
        loader = getattr(i2v_models, f"load_{spec['loader']}")
        assert callable(loader)
