"""Put music under a voice track, and put the result on the video.

  python mix.py VOICE.wav MUSIC OUT.wav
  python mix.py VOICE.wav MUSIC OUT.mp4 --video VIDEO.mp4

The music goes down while the voice speaks and comes back up in the gaps. The picture is not changed."""
import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from common import SAMPLE_RATE, loudness_curve, moving_average, run_ffmpeg

PEAK = 0.84             # about -1.5 dB, so the sound does not distort when TikTok or YouTube compresses it again


def rms(audio):
    return float(np.sqrt(np.mean(np.square(audio)))) if len(audio) else 0.0


def read_stereo(path):
    stdout, _ = run_ffmpeg("-i", path, "-vn", "-f", "f32le", "-ar", SAMPLE_RATE, "-ac", 2, "-")
    return np.frombuffer(stdout, "<f4").reshape(-1, 2).astype(float)


def speaking(voice):
    """Two masks: where the voice sounds, and the same with the short pauses between words filled in."""
    level = loudness_curve(voice, 2400)
    heard = level[level > 1e-4]
    if not len(heard):
        raise SystemExit("The voice track is silent.")
    sounding = level > np.percentile(heard, 95) * 0.05
    return sounding, moving_average(sounding.astype(float), int(0.4 * SAMPLE_RATE)) > 0.02


def mix(voice, music, under=10.0, gaps=2.0):
    """Voice (mono) over music (stereo). The music is `under` dB below the voice while it speaks,
    and `gaps` dB below it the rest of the time."""
    length = len(voice)
    bed = np.zeros((length, 2))
    bed[:min(length, len(music))] = music[:length]
    sounding, talk = speaking(voice)
    if rms(bed) > 0:
        voice_level = rms(voice[sounding])
        low, high = (voice_level * 10 ** (-db / 20) / rms(bed) for db in (under, gaps))
        gain = np.where(talk, low, high)
        for _ in range(2):                      # slow changes, so nobody hears the music being turned down
            edge = np.pad(gain, 6000, "edge")
            gain = moving_average(edge, 6000)[6000:-6000]
        fade = min(length, int(0.6 * SAMPLE_RATE))
        gain[-fade:] *= np.linspace(1, 0, fade)
        bed *= gain[:, None]
    return voice[:, None] + bed


def loudness(path):
    """Loudness of a whole file in LUFS, the way TikTok and YouTube measure it."""
    _, stderr = run_ffmpeg("-i", path, "-vn", "-af", "loudnorm=print_format=json", "-f", "null", "-", loglevel="info")
    found = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr.decode("utf8", "replace"))
    return float(json.loads(found.group())["input_i"])


def finish(audio, out, video=None, target=-14.0):
    """Bring the mix to the right loudness and write it, with the video if there is one."""
    with tempfile.TemporaryDirectory() as folder:
        raw = Path(folder) / "mix.wav"
        sf.write(raw, audio, SAMPLE_RATE, subtype="FLOAT")
        level = f"volume={target - loudness(raw):.2f}dB,alimiter=limit={PEAK}:level=0:latency=1"
        if video:
            run_ffmpeg("-y", "-i", video, "-i", raw, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                       "-af", level, "-ar", SAMPLE_RATE, "-c:a", "aac", "-b:a", "224k", "-movflags", "+faststart", out)
        else:
            run_ffmpeg("-y", "-i", raw, "-af", level, "-ar", SAMPLE_RATE, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("voice", type=Path, help="the voice track made by fit.py")
    parser.add_argument("music", type=Path, help="any sound file ffmpeg can read")
    parser.add_argument("out", type=Path)
    parser.add_argument("--video", type=Path, help="put the mix on this video")
    parser.add_argument("--under", type=float, default=10, help="dB the music is below the voice (default 10)")
    parser.add_argument("--gaps", type=float, default=2, help="the same between the lines (default 2)")
    parser.add_argument("--loudness", type=float, default=-14, help="loudness of the result in LUFS (default -14)")
    options = parser.parse_args()
    if options.video and options.video.resolve() == options.out.resolve():
        raise SystemExit("OUT must be another file than the video.")

    voice, rate = sf.read(options.voice, dtype="float32", always_2d=True)
    if rate != SAMPLE_RATE:
        raise SystemExit(f"The voice track must be {SAMPLE_RATE} Hz. Make it with fit.py.")
    music = read_stereo(options.music)
    if len(music) < len(voice):
        print(f"note: the music is only {len(music) / SAMPLE_RATE:.1f} s, the rest has no music")
    finish(mix(voice.mean(axis=1).astype(float), music, options.under, options.gaps),
           options.out, options.video, options.loudness)
    print(f"{options.out}: {loudness(options.out):.1f} LUFS")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
