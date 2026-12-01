"""Check that everything the product → finished-video workflow needs is in place.

  python pilot/scripts/check_env.py

Prints one line per requirement: OK, MISSING, or TODO (needs a decision or a manual step).
"""
import importlib.util
import os
import shutil
import subprocess
from pathlib import Path

import common

results = []


def check(name, ok, detail="", todo=False, hint=""):
    """detail is always shown; hint only when the check fails."""
    status = "OK" if ok else ("TODO" if todo else "MISSING")
    if hint and not ok:
        detail = f"{detail}; {hint}" if detail else hint
    results.append(status)
    print(f"[{status:7}] {name}" + (f": {detail}" if detail else ""))


def tool_version(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.splitlines()[0]
    except Exception:
        return None


def main():
    import yaml
    cfg = yaml.safe_load((common.ROOT / "config.yaml").read_text(encoding="utf-8"))

    print("== Tools")
    ff = shutil.which("ffmpeg") or (Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft/WinGet/Links/ffmpeg.exe")
    check("ffmpeg", Path(ff).exists(), tool_version([str(ff), "-version"]) or "")
    check("ffmpeg NVENC (GPU encoding)", common.has_nvenc())
    git = shutil.which("git")
    check("git", bool(git))
    if git:
        name = subprocess.run([git, "config", "--get", "user.name"], capture_output=True, text=True).stdout.strip()
        check("git identity (user.name/email)", bool(name), todo=True,
              hint="run: git config --global user.name / user.email")
    check("Chinese caption font (Microsoft YaHei)", Path(r"C:\Windows\Fonts\msyh.ttc").exists())

    print("== Python packages")
    for pkg in ["faster_whisper", "ctranslate2", "yaml", "openpyxl"]:
        check(pkg, importlib.util.find_spec(pkg) is not None, hint="pip install -r requirements.txt")

    print("== GPU / speech-to-text")
    common.add_cuda_dll_dirs()
    try:
        import ctranslate2
        check("CUDA visible to ctranslate2", ctranslate2.get_cuda_device_count() > 0)
    except Exception as e:
        check("CUDA visible to ctranslate2", False, str(e))
    model = cfg["asr"]["model"]
    models = Path(cfg["paths"]["models"])
    manual = models / f"faster-whisper-{model}"
    weights = list((models / f"models--Systran--faster-whisper-{model}").glob("snapshots/*/model.bin"))
    weights += [manual / "model.bin"] if (manual / "model.bin").exists() else []
    complete = any(w.stat().st_size > 100_000_000 for w in weights)
    needed = ["config.json", "preprocessor_config.json", "tokenizer.json", "vocabulary.json"]
    missing = [f for f in needed if manual.exists() and not (manual / f).exists()]
    check(f"Whisper model '{model}' downloaded", complete and not missing, todo=True,
          hint=f"missing in {manual}: {', '.join(missing)}" if missing
          else f"put model.bin + {', '.join(needed)} in {manual}")

    print("== Agent (picks segments, runs the skills)")
    skills = common.ROOT / ".claude" / "skills"
    for s in ["transcribe", "find-segments", "cut-assemble", "captions", "make-clip"]:
        check(f"skill {s}", (skills / s / "SKILL.md").exists())
    check("claude CLI (for unattended runs)", bool(shutil.which("claude")), todo=True,
          hint="needed only to run the workflow without this desktop app")

    print("== Inputs")
    paths = cfg["paths"]
    products = list(Path(paths["products"]).glob("*.yaml"))
    check("product files", bool(products), f"{len(products)} in {paths['products']}")
    for key, label in [("replays", "livestream replays"), ("product_shots", "product shots"),
                       ("published", "published reference videos"), ("music", "background music")]:
        folder = Path(paths[key])
        n = sum(1 for p in folder.rglob("*") if p.suffix.lower() in {".mp4", ".mov", ".mp3", ".m4a", ".wav"}) if folder.exists() else 0
        check(label, n > 0, f"{n} files in {folder}", todo=n == 0)

    print()
    print(f"{results.count('OK')} OK, {results.count('TODO')} TODO, {results.count('MISSING')} MISSING")


if __name__ == "__main__":
    main()
