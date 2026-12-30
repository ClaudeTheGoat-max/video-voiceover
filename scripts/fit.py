"""Fit one take to a video: find each line in it, shorten the pauses, put every line at its time.

  python fit.py TAKE.wav LINES.json OUT.wav VIDEO_SECONDS [--pause 0.20] [--faster 1.10]

LINES.json is the whole script, line by line, in the order it is spoken:
  [[earliest_start, latest_end, "words of the line"], ...]     (times in seconds)
OUT.wav has only the voice, is as long as the video, and is 48 kHz mono. Add music with mix.py."""
import argparse
import difflib
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from common import SAMPLE_RATE, hear, hear_words, loudness_curve, misheard, run_ffmpeg, words

QUIET = 0.07            # below this share of the loud parts counts as silence
SHORTEST_GAP = 0.05     # seconds of silence before it counts as a pause
BETWEEN_LINES = 0.06    # seconds that always stay between two lines


def samples(seconds):
    return int(seconds * SAMPLE_RATE)


def resample(audio, rate):
    """Change the sample rate to 48 kHz."""
    if rate == SAMPLE_RATE:
        return audio
    spectrum = np.fft.rfft(audio)
    length = int(len(audio) * SAMPLE_RATE / rate)
    wider = np.zeros(length // 2 + 1, complex)
    keep = min(len(spectrum), len(wider))
    wider[:keep] = spectrum[:keep] * length / len(audio)
    return np.fft.irfft(wider, length)


def find_pauses(audio):
    """All silent stretches, as (first sample, last sample)."""
    level = loudness_curve(audio)
    silent = (level <= np.percentile(level, 95) * QUIET).astype(int)
    change = np.diff(np.concatenate([[0], silent, [0]]))
    return [(start, end) for start, end in zip(np.where(change == 1)[0], np.where(change == -1)[0])
            if end - start > SHORTEST_GAP * SAMPLE_RATE]


def shorten_pauses(audio, longest):
    """Cut the middle out of every long pause. The breath just before the next word stays."""
    keep, fade = samples(longest), samples(0.012)
    ramp = np.linspace(0, 1, fade)
    for start, end in reversed(find_pauses(audio)):
        if start < fade or end > len(audio) - fade or end - start <= keep:
            continue
        before = audio[:start + keep // 3]
        after = audio[end - (keep - keep // 3):]
        joined = before[-fade:] * (1 - ramp) + after[:fade] * ramp
        audio = np.concatenate([before[:-fade], joined, after[fade:]])
    return audio


def speed_up(audio, factor):
    """Play faster with the same pitch."""
    if factor <= 1.001:
        return audio
    raw = ["-f", "f32le", "-ar", SAMPLE_RATE, "-ac", 1]
    stdout, _ = run_ffmpeg(*raw, "-i", "-", "-af", f"rubberband=tempo={factor}:formant=preserved:pitchq=quality",
                           *raw, "-", stdin=audio.astype("<f4").tobytes())
    return np.frombuffer(stdout, "<f4")


def line_changes(lines, heard):
    """Where one line ends and the next begins, in seconds, going by the words Whisper heard."""
    wanted = [word for _, _, text in lines for word in words(text)]
    times = np.full((len(wanted), 2), np.nan)
    matcher = difflib.SequenceMatcher(None, wanted, [word for word, _, _ in heard], autojunk=False)
    for i, j, size in matcher.get_matching_blocks():
        for n in range(size):
            times[i + n] = heard[j + n][1:]
    changes, position = [], 0
    for _, _, text in lines[:-1]:
        position += len(words(text))
        near = [t for t in (times[position - 1, 1], times[position, 0]) if not np.isnan(t)]
        if not near:
            raise SystemExit(f"Cannot find the end of this line in the take: {text}")
        changes.append(float(np.mean(near)))
    return changes


def choose_cuts(lines, changes, pauses):
    """The best place to cut after each line, chosen for all lines together.

    Whisper's times are a little off, so a cut goes into a real pause: a long one, close to the time
    where the line changes. Every line must also be long enough for its words."""
    best = {0: (0.0, [0])}      # last cut -> (cost, all cuts so far)
    for (_, _, text), change in zip(lines, changes):
        shortest = max(0.35, 0.13 * len(words(text))) * SAMPLE_RATE
        reached = {}
        for start, end in pauses:
            distance = max(start / SAMPLE_RATE - change, change - end / SAMPLE_RATE, 0)
            cost = distance - 0.8 * min((end - start) / SAMPLE_RATE, 0.9)
            if cost >= 1.0:
                continue
            cut = (start + end) // 2
            options = [(so_far + cost, cuts + [cut])
                       for last, (so_far, cuts) in best.items() if cut - last > shortest]
            if options:
                reached[cut] = min(options)
        if not reached:
            raise SystemExit(f"There is no pause after this line: {text}")
        best = reached
    return min(best.values())[1]


def trim(audio, loud):
    """Remove the silence around a line, but keep the breath before and the tail after."""
    speaking = np.where(loudness_curve(audio) > loud * QUIET)[0]
    if not len(speaking):
        raise SystemExit("One of the lines is silent in this take. Use another take.")
    return audio[max(0, speaking[0] - samples(0.05)):speaking[-1] + samples(0.09)]


def soften_ends(audio):
    """Tiny fades, so a cut never clicks."""
    audio, fade = np.array(audio), samples(0.01)
    audio[:fade] *= np.linspace(0, 1, fade)
    audio[-4 * fade:] *= np.linspace(1, 0, 4 * fade)
    return audio


def check_lines(lines, length):
    """Stop early if the plan cannot work."""
    if not lines:
        raise SystemExit("There are no lines.")
    for start, end, text in lines:
        if not words(text):
            raise SystemExit(f"A line has no words: {text!r}")
        if not 0 <= start < end <= length:
            raise SystemExit(f"The times {start}-{end} do not fit in a video of {length} s: {text}")
    if any(a[0] > b[0] for a, b in zip(lines, lines[1:])):
        raise SystemExit("The lines must be in the order they are spoken.")


def fit(take, lines, length, longest_pause=0.20, fastest=1.10):
    """Returns (the voice track, a report with one entry per line)."""
    check_lines(lines, length)
    audio, rate = sf.read(take, dtype="float32", always_2d=True)
    audio = resample(audio.mean(axis=1).astype(float), rate)
    cuts = choose_cuts(lines, line_changes(lines, hear_words(take)), find_pauses(audio)) + [len(audio)]
    loud = np.percentile(loudness_curve(audio), 95)

    track, report, free = np.zeros(samples(length)), [], 0.0
    for (earliest, latest, text), start, end in zip(lines, cuts, cuts[1:]):
        line = shorten_pauses(trim(audio[start:end], loud), longest_pause)
        begin = max(earliest, free)                 # a line that is a bit long pushes the next one
        room = latest - begin
        factor = min(fastest, max(1.0, len(line) / SAMPLE_RATE / room)) if room > 0 else fastest
        line = soften_ends(speed_up(line, factor))
        at = samples(begin)
        part = line[:max(0, len(track) - at)]
        track[at:at + len(part)] += part
        seconds = len(line) / SAMPLE_RATE
        free = begin + seconds + BETWEEN_LINES
        report.append({"text": text, "start": begin, "end": begin + seconds, "latest_end": latest,
                       "speed": factor, "fits": seconds <= room + 0.02})
    return track, report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("take", type=Path)
    parser.add_argument("lines", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("length", type=float, help="length of the video in seconds")
    parser.add_argument("--pause", type=float, default=0.20, help="longest pause inside a line (default 0.20 s)")
    parser.add_argument("--faster", type=float, default=1.10, help="most a line may be sped up (default 1.10)")
    options = parser.parse_args()

    lines = json.loads(options.lines.read_text("utf8"))
    track, report = fit(options.take, lines, options.length, options.pause, options.faster)
    for line in report:
        print(f"  {line['start']:5.2f}-{line['end']:5.2f} (room to {line['latest_end']:5.2f}) "
              f"x{line['speed']:.2f} {'ok  ' if line['fits'] else 'LONG'} {line['text'][:60]}")
    sf.write(options.out, track / max(1, np.abs(track).max() / 0.95), SAMPLE_RATE)
    wrong = misheard(" ".join(text for _, _, text in lines), hear(options.out))
    print("misheard after fitting:", wrong or "nothing")
    if not all(line["fits"] for line in report):
        raise SystemExit("A line is too long: use another take, fewer words, or give it more room.")
    print("everything fits")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
