"""Say a text with a voice you describe in words (Qwen3-TTS VoiceDesign, on your own graphics card).

  python speak.py --text "Hello." --voice casual-guy --takes 4 --out takes
  python speak.py --file script.txt --voice "A tired young woman, close to the microphone" --out takes

Every take is one unbroken recording, OUT/<name>_<voice>_<seed>.wav, with one entry in OUT/takes.json.
The same command gives the same takes again; another --seed gives new ones.
The person changes a little from take to take, so say a whole script in ONE take."""
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import soundfile as sf

from common import hear, misheard, words
from settings import ROOT, VOICE_MODEL

NATURAL_SPREAD = (2.4, 3.0)     # semitones; a rule of thumb, see README
STEPS_PER_SECOND = 12.5         # the model makes this many steps for one second of sound


def load_voices():
    return json.loads((ROOT / "voices.json").read_text("utf8"))


def step_limit(text):
    """Enough steps for a slow reading. Stops a take that would never end."""
    return min(4096, int(STEPS_PER_SECOND * (len(words(text)) / 1.6 + 6)))


def measure(audio, rate, text):
    """Numbers that say something about how a take sounds: pace, pitch and pauses."""
    import librosa

    hop, step = 240, 240 / rate
    level = librosa.feature.rms(y=audio, frame_length=960, hop_length=hop)[0]
    speaking = level > np.percentile(level, 95) * 0.08
    frames = np.where(speaking)[0]
    first, last = frames[0], frames[-1]

    pauses, silent = [], 0
    for frame in range(first, last + 1):
        if speaking[frame]:
            if silent * step > 0.18:
                pauses.append(round(silent * step, 2))
            silent = 0
        else:
            silent += 1

    pitch = librosa.yin(audio, fmin=65, fmax=330, sr=rate, frame_length=2048, hop_length=hop)[:len(speaking)]
    pitch = pitch[speaking[:len(pitch)] & (pitch > 70) & (pitch < 320)]
    middle = np.median(pitch)
    semitones = 12 * np.log2(pitch / middle)
    semitones = semitones[abs(semitones) < 9]       # further away than this is a mistake of the pitch finder
    return {
        "seconds": round(len(audio) / rate, 2),
        "words_per_second": round(len(words(text)) / float((last - first) * step), 2),
        "pitch_hz": int(middle),
        "pitch_spread": round(float(semitones.std()), 2),
        "pauses": pauses,
        "peak": round(float(np.abs(audio).max()), 2),
    }


def rank(takes):
    """Names of the takes, best first: fewest misheard words, then the most natural pitch spread."""
    low, high = NATURAL_SPREAD

    def key(name):
        take = takes[name]
        spread = take["pitch_spread"]
        return len(take["misheard"] or []), max(low - spread, spread - high, 0), name

    return sorted(takes, key=key)


def load_model():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    warnings.filterwarnings("ignore")
    if not VOICE_MODEL.exists():
        raise SystemExit(f"The voice model is missing: {VOICE_MODEL}\nRun scripts/install.py first.")
    import torch
    from qwen_tts import Qwen3TTSModel

    if not torch.cuda.is_available():
        raise SystemExit("No NVIDIA graphics card was found. The voice model needs one.")
    return Qwen3TTSModel.from_pretrained(
        str(VOICE_MODEL), device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    script = parser.add_mutually_exclusive_group(required=True)
    script.add_argument("--text", help="the words to say")
    script.add_argument("--file", type=Path, help="a text file with the words to say")
    parser.add_argument("--voice", action="append", required=True,
                        help="a name from voices.json or a description in words; can be given several times")
    parser.add_argument("--out", type=Path, required=True, help="folder for the takes")
    parser.add_argument("--name", default="take", help="start of the file names")
    parser.add_argument("--takes", type=int, default=3, help="takes per voice (default 3)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--language", default="English")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--together", type=int, default=6, help="takes made at once; lower it if memory runs out")
    options = parser.parse_args()

    text = (options.text or options.file.read_text("utf8")).strip()
    if not text:
        raise SystemExit("There is nothing to say: the text is empty.")
    options.out.mkdir(parents=True, exist_ok=True)
    log_file = options.out / "takes.json"
    log = json.loads(log_file.read_text("utf8")) if log_file.exists() else {}
    voices = load_voices()
    jobs = [(voice if voice in voices else "own", voices.get(voice, voice), options.seed + n)
            for voice in options.voice for n in range(options.takes)]

    began = time.time()
    model = load_model()
    import torch
    print(f"voice model loaded in {time.time() - began:.0f} s", flush=True)

    extra = {"temperature": options.temperature} if options.temperature else {}
    made = {}
    for at in range(0, len(jobs), options.together):    # several takes at once cost about the same time as one
        part = jobs[at:at + options.together]
        began = time.time()
        torch.manual_seed(options.seed + at)
        torch.cuda.manual_seed_all(options.seed + at)
        sounds, rate = model.generate_voice_design(
            text=[text] * len(part), instruct=[description for _, description, _ in part],
            language=options.language, max_new_tokens=step_limit(text), **extra)
        print(f"{len(part)} takes made in {time.time() - began:.0f} s", flush=True)

        for (label, description, seed), sound in zip(part, sounds):
            audio = np.asarray(sound, "float32").ravel()
            file = options.out / f"{options.name}_{label}_{seed}.wav"
            sf.write(file, audio, rate)
            take = measure(audio, rate, text)
            # The small Whisper model only knows English, so other languages are not checked.
            take["misheard"] = misheard(text, hear(file)) if options.language == "English" else None
            take.update(voice=description, text=text)
            log[file.name] = made[file.name] = take
            checked = "not checked" if take["misheard"] is None else take["misheard"] or "nothing"
            print(f"{file.name}: {take['seconds']} s, {take['words_per_second']} words/s, "
                  f"pitch {take['pitch_hz']} Hz, spread {take['pitch_spread']}, "
                  f"pauses {take['pauses']}, misheard: {checked}", flush=True)
        log_file.write_text(json.dumps(log, indent=1, ensure_ascii=False), "utf8")
    print("best by the numbers:", ", ".join(rank(made)[:3]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
