"""Where things are. Uses only Python itself, because install.py needs it before anything is installed."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _from_environment(name, default):
    return Path(os.environ.get(name) or default).absolute()


# The models live next to the code unless VOICEOVER_HOME says otherwise.
HOME = _from_environment("VOICEOVER_HOME", ROOT)
VOICE_MODEL = _from_environment("VOICEOVER_MODEL", HOME / "models" / "qwen3-voicedesign")
WHISPER_MODEL = _from_environment("VOICEOVER_WHISPER", HOME / "models" / "ggml-base.en.bin")


def find_program(name):
    """Full path of a program in PATH, or None.

    Windows also looks in the current folder, and looks there first. That is skipped here, so a file called
    ffmpeg.exe in a folder of downloaded videos is never run."""
    file = f"{name}.exe" if os.name == "nt" else name
    here = Path.cwd().resolve()
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        folder = Path(entry.strip('"'))
        program = folder / file
        if folder.is_absolute() and folder.resolve() != here and program.is_file() and os.access(program, os.X_OK):
            return str(program)
    return None


def find_ffmpeg():
    """Full path of ffmpeg, or None. FFMPEG can point to another one than the one in PATH."""
    chosen = os.environ.get("FFMPEG")
    if chosen and not Path(chosen).is_absolute():
        raise SystemExit("FFMPEG must be the full path of the program.")
    return chosen or find_program("ffmpeg")
