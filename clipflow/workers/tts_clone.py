"""Use a local VoxCPM2 voice from a separate Python environment."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def synthesize(out: Path, lines: list[str], gpu_slot) -> list[Path]:
    from ..settings import ROOT

    lines = [line.strip() for line in lines]
    default = ROOT.parent / "2" / "1" / "data" / "production" / "voice_profiles" / "store-narrator.json"
    profile_path = Path(os.environ.get("CLIPFLOW_VOXCPM_PROFILE", str(default))).resolve()
    if not profile_path.is_file():
        raise RuntimeError(f"VoxCPM2 voice profile missing: {profile_path}")
    profile = json.loads(profile_path.read_text(encoding="utf-8-sig"))
    for key in ("python", "model", "prompt_wav", "reference_wav"):
        profile[key] = str((profile_path.parent / profile[key]).resolve())
        if not Path(profile[key]).exists():
            raise RuntimeError(f"VoxCPM2 {key} missing: {profile[key]}")
    fingerprint = hashlib.sha256(b"voxcpm2-v1" + json.dumps(profile, sort_keys=True).encode())
    for key in ("prompt_wav", "reference_wav"):
        fingerprint.update(Path(profile[key]).read_bytes())
    prefix = fingerprint.hexdigest()
    waves = [out / f"{hashlib.sha256(f'{prefix}|{line}'.encode()).hexdigest()[:20]}.wav" for line in lines]
    missing = {wav: line for wav, line in zip(waves, lines, strict=True) if not wav.is_file()}
    if not missing:
        return waves

    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        parts = {wav: Path(tmp) / wav.name for wav in missing}
        payload = {"profile": profile, "clips": [(missing[wav], str(part)) for wav, part in parts.items()]}
        env = {**os.environ, "HF_HUB_OFFLINE": "1"}
        with gpu_slot("VoxCPM2 voice-over"):
            run = subprocess.run([profile["python"], "-I", "-X", "utf8", "-u", __file__],
                                 input=json.dumps(payload), capture_output=True, encoding="utf-8",
                                 errors="replace", env=env, timeout=900)
        if run.returncode:
            raise RuntimeError(f"VoxCPM2 synthesis failed ({run.returncode}): {run.stderr[-2000:]}")
        for wav, part in parts.items():
            os.replace(part, wav)
    return waves


def _worker() -> None:
    import numpy as np
    import soundfile as sf
    from voxcpm import VoxCPM

    payload = json.load(sys.stdin)
    profile = payload["profile"]
    model = VoxCPM.from_pretrained(profile["model"], load_denoiser=False, local_files_only=True, optimize=False)
    rate = model.tts_model.sample_rate
    for text, path in payload["clips"]:
        voice = model.generate(text=text, prompt_wav_path=profile["prompt_wav"], prompt_text=profile["prompt_text"],
                               reference_wav_path=profile["reference_wav"], cfg_value=2.0, inference_timesteps=10)
        if voice.size == 0 or not np.isfinite(voice).all() or np.max(np.abs(voice)) < 1e-4:
            raise RuntimeError("VoxCPM2 generated empty or invalid speech")
        # Leave silence available for the line-specific pause Clipflow adds after the voice.
        sf.write(path, np.pad(voice, (0, rate // 2)), rate, subtype="PCM_16")


if __name__ == "__main__":
    _worker()
