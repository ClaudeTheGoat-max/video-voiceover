"""Set everything up in the skill's own folder. Run it with any Python 3.11-3.13.

  python scripts/install.py --check       only look at what is there
  python scripts/install.py               make .venv and download the models (about 8 GB on disk)

Nothing is changed outside this folder. To uninstall, delete the folder."""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOME = Path(os.environ.get("VOICEOVER_HOME") or ROOT)
VENV = ROOT / ".venv"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

TORCH = ["torch==2.11.0", "torchaudio==2.11.0", "--index-url", "https://download.pytorch.org/whl/cu130"]
VOICE_REPO = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
VOICE_REVISION = "5ecdb67327fd37bb2e042aab12ff7391903235d3"
VOICE_MODEL = Path(os.environ.get("VOICEOVER_MODEL") or HOME / "models" / "qwen3-voicedesign")
WHISPER_URL = ("https://huggingface.co/ggerganov/whisper.cpp/resolve/"
               "5359861c739e955e79d9a303bcbc70fb988958b1/ggml-base.en.bin")
WHISPER_SHA256 = "a03779c86df3323075f5e796cb2ce5029f00ec8869eee3fdfb897afe36c6d002"
WHISPER_MODEL = Path(os.environ.get("VOICEOVER_WHISPER") or HOME / "models" / "ggml-base.en.bin")


def missing_ffmpeg():
    """What is wrong with ffmpeg, or nothing."""
    program = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if not program:
        return "ffmpeg was not found"
    filters = subprocess.run([program, "-hide_banner", "-filters"], capture_output=True, text=True).stdout.split()
    lacking = [name for name in ("whisper", "rubberband") if name not in filters]
    return f"this ffmpeg has no {' and no '.join(lacking)} filter" if lacking else None


def packages_ready():
    if not PYTHON.exists():
        return False
    test = "import torch, transformers, librosa, soundfile, importlib.util as u; assert u.find_spec('qwen_tts')"
    return subprocess.run([PYTHON, "-c", test], capture_output=True).returncode == 0


def sha256(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def status():
    ffmpeg_problem = missing_ffmpeg()
    return {
        "ffmpeg with Whisper and Rubber Band": (not ffmpeg_problem, ffmpeg_problem),
        "NVIDIA graphics card": (bool(shutil.which("nvidia-smi")), "nvidia-smi was not found"),
        "Python packages (3.5 GB)": (packages_ready(), "not installed yet"),
        "voice model (4.3 GB)": ((VOICE_MODEL / "model.safetensors").exists(), "not downloaded yet"),
        "Whisper model (148 MB)": (WHISPER_MODEL.exists(), "not downloaded yet"),
    }


def show(state):
    for name, (ready, problem) in state.items():
        print(f"  {'ok     ' if ready else 'MISSING'} {name}{'' if ready else ': ' + problem}")


def install_packages():
    if not PYTHON.exists():
        subprocess.run([sys.executable, "-m", "venv", VENV], check=True)
    pip = [PYTHON, "-m", "pip", "install"]
    subprocess.run([*pip, *TORCH], check=True)
    subprocess.run([*pip, "-r", ROOT / "requirements.txt"], check=True)
    # Without its dependencies: the only one missing from requirements.txt is gradio, for a web page we do not use.
    subprocess.run([*pip, "--no-deps", "qwen-tts==0.1.1"], check=True)


def download_voice():
    code = ("import sys; from huggingface_hub import snapshot_download; "
            "snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])")
    subprocess.run([PYTHON, "-c", code, VOICE_REPO, VOICE_REVISION, VOICE_MODEL], check=True)


def download_whisper():
    WHISPER_MODEL.parent.mkdir(parents=True, exist_ok=True)
    partial = WHISPER_MODEL.with_suffix(".part")
    urllib.request.urlretrieve(WHISPER_URL, partial)
    if sha256(partial) != WHISPER_SHA256:
        partial.unlink()
        raise SystemExit("The Whisper model did not arrive intact. Run this again.")
    partial.replace(WHISPER_MODEL)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="only look, change nothing")
    options = parser.parse_args()
    state = status()
    if not options.check:
        if not (3, 11) <= sys.version_info[:2] <= (3, 13):
            raise SystemExit("Run this with Python 3.11, 3.12 or 3.13.")
        steps = {"Python packages (3.5 GB)": install_packages, "voice model (4.3 GB)": download_voice,
                 "Whisper model (148 MB)": download_whisper}
        for name, step in steps.items():
            if not state[name][0]:
                print(f"installing: {name}", flush=True)
                step()
        state = status()
    show(state)
    if not all(ready for ready, _ in state.values()):
        raise SystemExit("Not ready yet.")
    print(f"Ready. Run the scripts with {PYTHON}")


if __name__ == "__main__":
    main()
