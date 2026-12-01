"""Shared helpers for the pilot scripts."""
import json
import os
import shutil
import subprocess
import sys
import threading as _threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def add_cuda_dll_dirs():
    """On Windows, make the pip-installed NVIDIA DLLs (cuBLAS, cuDNN) findable."""
    if os.name != "nt":
        return
    site = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if not site.exists():
        return
    for bin_dir in site.glob("*/bin"):
        os.add_dll_directory(str(bin_dir))
        os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


def resolve_whisper_model(name):
    """Prefer a hand-downloaded folder models/faster-whisper-<name>/ (with model.bin);
    otherwise return the name so faster-whisper downloads it from Hugging Face."""
    if Path(name).is_dir():
        return str(Path(name))
    local = ROOT / "models" / f"faster-whisper-{name}"
    if (local / "model.bin").exists():
        return str(local)
    return name


def ffmpeg_bin(name="ffmpeg"):
    found = shutil.which(name)
    if found:
        return found
    # winget installs a shim here; a shell opened before the install may not have it on PATH
    shim = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Links" / f"{name}.exe"
    if shim.exists():
        return str(shim)
    sys.exit(f"{name} not found. Install it with: winget install Gyan.FFmpeg")


def run(cmd, cwd=None):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    result = subprocess.run([str(c) for c in cmd], cwd=cwd)
    if result.returncode != 0:
        sys.exit(f"command failed with exit code {result.returncode}")


def probe(path):
    out = subprocess.run(
        [ffmpeg_bin("ffprobe"), "-v", "error", "-print_format", "json",
         "-show_format", "-show_streams", str(path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
    ).stdout  # ffprobe prints UTF-8; without this, Windows decodes it as GBK and fails
    return json.loads(out)


def has_nvenc():
    out = subprocess.run([ffmpeg_bin(), "-hide_banner", "-encoders"],
                         capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
    return "h264_nvenc" in out


def video_encoder_args():
    if has_nvenc():
        return ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "21"]
    return ["-c:v", "libx264", "-preset", "medium", "-crf", "20"]


def fmt_ts(seconds):
    h = int(seconds // 3600)
    m = int(seconds % 3600 // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def parse_ts(value):
    """Accept seconds ('754.2') or a clock time ('1:02:34' / '12:34.5')."""
    if value is None:
        return None
    value = str(value).strip()
    if ":" not in value:
        return float(value)
    total = 0.0
    for part in value.split(":"):
        total = total * 60 + float(part)
    return total


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


GPU_LOCKS = ROOT / "pilot" / "work" / ".gpu"


class gpu_slot:
    """One of `WHISPER_SLOTS` (default 1) machine-wide slots for a Whisper job, held while the model
    is loaded and running. Five large-v3 jobs at once overflowed the 16 GB card and each took over
    4 hours on a 6-hour replay (2026-11-28); one at a time, each takes minutes. The lock is an OS
    file lock: it is released when the process ends, however it ends, so a killed job never leaves
    the slot taken."""

    def __init__(self, label=""):
        self.label, self.handle = label, None

    def __enter__(self):
        import time

        slots = max(1, int(os.environ.get("WHISPER_SLOTS", "1")))
        GPU_LOCKS.mkdir(parents=True, exist_ok=True)
        waited, t0 = False, time.time()
        while True:
            for n in range(slots):
                f = open(GPU_LOCKS / f"whisper{n}.lock", "a+b")  # noqa: SIM115  held until __exit__
                if _try_lock(f):
                    self.handle = f
                    if waited:
                        print(f"  GPU free after {time.time() - t0:.0f}s of waiting", flush=True)
                    return self
                f.close()
            if not waited:
                print(f"  waiting for the GPU (another Whisper job is running) {self.label}", flush=True)
                waited = True
            time.sleep(2)

    def __exit__(self, *exc):
        if self.handle:
            _unlock(self.handle)
            self.handle.close()
            self.handle = None


def _try_lock(f) -> bool:
    try:
        if os.name == "nt":
            import msvcrt

            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock(f) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


# ---- child processes that never outlive their task -----------------------------------------------
# 2026-11-28: five Whisper processes kept running for up to 15 hours after their tasks had failed (the
# step timed out, or the worker was restarted): they held the GPU and starved everything else.

STOP = _threading.local()  # STOP.check: set by the platform for the task this thread runs; raises to stop


def run_watched(cmd, every_s: float = 2.0):
    """subprocess.run(cmd, check=True), but the task can stop it: every `every_s` STOP.check() is called
    (when the platform set one for this thread), and if it raises, the child and its children are killed
    and the exception goes on. The child also gets --parent-pid so it ends itself if we die."""
    proc = subprocess.Popen(cmd)
    try:
        while True:
            try:
                code = proc.wait(timeout=every_s)
                break
            except subprocess.TimeoutExpired:
                check = getattr(STOP, "check", None)
                if check:
                    check()
    except BaseException:
        kill_tree(proc.pid)
        raise
    if code != 0:
        raise subprocess.CalledProcessError(code, cmd)


def kill_tree(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
    else:
        import contextlib
        import signal

        with contextlib.suppress(OSError):
            os.killpg(os.getpgid(pid), signal.SIGKILL)


def parent_alive(pid: int) -> bool:
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    import ctypes

    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if not handle:
        return False
    try:
        return kernel32.WaitForSingleObject(handle, 0) == 0x00000102  # WAIT_TIMEOUT: still running
    finally:
        kernel32.CloseHandle(handle)


def watch_parent(pid: int | None, every_s: float = 5.0) -> None:
    """End this process when `pid` is gone (Windows doesn't end children with their parent)."""
    if not pid:
        return

    def loop():
        import time

        while True:
            time.sleep(every_s)
            if not parent_alive(pid):
                os._exit(3)

    _threading.Thread(target=loop, name="watch-parent", daemon=True).start()
