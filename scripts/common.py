"""Settings and helpers shared by the scripts: where the models are, ffmpeg, and Whisper."""
import difflib
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# The models live next to the code unless VOICEOVER_HOME says otherwise.
HOME = Path(os.environ.get("VOICEOVER_HOME") or ROOT)
VOICE_MODEL = Path(os.environ.get("VOICEOVER_MODEL") or HOME / "models" / "qwen3-voicedesign")
WHISPER_MODEL = Path(os.environ.get("VOICEOVER_WHISPER") or HOME / "models" / "ggml-base.en.bin")
SAMPLE_RATE = 48000


def ffmpeg():
    """Path of the ffmpeg program (set FFMPEG to use another one than the one in PATH)."""
    found = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if not found:
        raise SystemExit("ffmpeg was not found. Install it, or set FFMPEG to its full path.")
    return found


def run_ffmpeg(*arguments, stdin=None, cwd=None, loglevel="error"):
    """Run ffmpeg and return (stdout, stderr) as bytes. Stops with ffmpeg's own words if it fails."""
    command = [ffmpeg(), "-hide_banner", "-nostdin", "-loglevel", loglevel, *map(str, arguments)]
    if stdin is not None:
        command.remove("-nostdin")
    done = subprocess.run(command, input=stdin, capture_output=True, cwd=cwd)
    if done.returncode:
        raise SystemExit("ffmpeg failed:\n" + done.stderr.decode("utf8", "replace").strip())
    return done.stdout, done.stderr


def words(text):
    """The words of a text in lower case, without punctuation."""
    return re.findall(r"[a-z']+", text.lower().replace("\u2019", "'"))


def misheard(wanted, heard):
    """Differences between two texts, word by word, as "wanted -> heard"."""
    a, b = words(wanted), words(heard)
    changes = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    return [f"{' '.join(a[i:j]) or '(nothing)'} -> {' '.join(b[k:l]) or '(nothing)'}"
            for kind, i, j, k, l in changes if kind != "equal"]


def _whisper(wav, options):
    if not WHISPER_MODEL.exists():
        raise SystemExit(f"The Whisper model is missing: {WHISPER_MODEL}\nRun scripts/install.py first.")
    # The model is given by name from its own folder, because a filter option cannot hold "C:".
    stdout, _ = run_ffmpeg(
        "-i", Path(wav).resolve(),
        "-af", f"whisper=model={WHISPER_MODEL.name}:language=en:queue=30:{options}:destination=-",
        "-f", "null", "-", cwd=WHISPER_MODEL.parent)
    return stdout.decode("utf8", "replace")


def hear(wav):
    """What Whisper understands. Finds swallowed or invented words without anyone listening."""
    return " ".join(_whisper(wav, "format=text").split())


def hear_words(wav):
    """Every word Whisper hears, as (word, start, end) in seconds."""
    return parse_srt(_whisper(wav, "format=srt:max_len=1"))


def parse_srt(text):
    """(word, start, end) for every word of a subtitle text."""
    def seconds(clock):
        hours, minutes, rest = clock.replace(",", ".").split(":")
        return int(hours) * 3600 + int(minutes) * 60 + float(rest)

    pattern = r"(\d+:\d+:\d+,\d+) --> (\d+:\d+:\d+,\d+)\s*\n(.*)"
    return [(word, seconds(start), seconds(end))
            for start, end, line in re.findall(pattern, text) for word in words(line)]


def moving_average(signal, width):
    """Average over `width` samples around each sample. Fast for long sounds too."""
    padded = np.pad(signal, (width // 2 + 1, width - width // 2 - 1))
    total = np.cumsum(padded)
    return ((total[width:] - total[:-width]) / width)[:len(signal)]


def loudness_curve(signal, width=480):
    """How loud the sound is around each sample (RMS)."""
    return np.sqrt(np.maximum(moving_average(signal * signal, width), 0))
