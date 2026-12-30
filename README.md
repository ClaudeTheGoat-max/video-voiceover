# video-voiceover

A [Claude Code](https://claude.com/claude-code) skill that makes a human-sounding voiceover **and fits it to your video**. Free, offline, on your own graphics card.

[![tests](https://github.com/ClaudeTheGoat-max/video-voiceover/actions/workflows/tests.yml/badge.svg)](https://github.com/ClaudeTheGoat-max/video-voiceover/actions/workflows/tests.yml)

https://github.com/user-attachments/assets/1cab9e3a-be45-41dc-9666-6541592f7005

*Turn the sound on (18 seconds, also in [`docs/demo.mp4`](docs/demo.mp4)). Top: the take, as the voice said it. Bottom: the same take, with every line inside its scene. This is what you hear.*

## Why

Making a computer say a sentence is easy now. Making it fit a video is not: the pauses are too long, the lines drift away from their scenes, and sometimes a word is swallowed without anyone noticing. This skill does that second part.

1. **Speak.** You describe a voice in words ("a tired man around thirty, dry, not a presenter"). [Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign) says the whole script several times, and each take is measured: pace, pitch, pauses, misheard words.
2. **Fit.** Whisper finds where each line is in the best take. The line is cut out at a real pause, its long silences are shortened, and it is placed at its scene. If it is still too long, it is sped up by at most 10 %.
3. **Check.** Whisper listens to the finished track and lists every word that is not what you wrote.
4. **Mix.** Music goes down while the voice speaks and comes back in the gaps, at the loudness TikTok and YouTube use.

## What you need

- Windows or Linux with an NVIDIA graphics card and about 6 GB of free graphics memory
- Python 3.11-3.13
- ffmpeg with the `whisper` and `rubberband` filters. On Windows: `winget install Gyan.FFmpeg`
- About 8 GB of disk space

Tested on Windows 11 with an RTX 3080 and Python 3.13. On Linux only the automatic tests have run, without the voice model.

## Install

```bash
git clone https://github.com/ClaudeTheGoat-max/video-voiceover ~/.claude/skills/video-voiceover
cd ~/.claude/skills/video-voiceover
python scripts/install.py --check    # shows what is missing
python scripts/install.py            # downloads the voice (4.3 GB), Whisper (148 MB) and the Python packages (3.5 GB)
```

Everything stays in that folder. Delete the folder to uninstall.

## Use

In Claude Code, just ask: *"Make a voiceover for video.mp4, relaxed, like a friend talking."*

Or run the scripts yourself, with the Python in `.venv` (`.venv/Scripts/python.exe` on Windows, `.venv/bin/python` on Linux):

```bash
python scripts/speak.py --file examples/script.txt --voice dry-humour --voice casual-guy --takes 3 --out takes
python scripts/fit.py takes/take_casual-guy_2.wav examples/lines.json voice.wav 18
python scripts/mix.py voice.wav music.mp3 out.mp4 --video video.mp4
```

The first two commands make the voice in the example above. `lines.json` says when each line may start and when it must be finished:

```json
[
 [0.3, 4.6, "So, the lamp on my desk stopped working, and I decided to fix it myself."],
 [5.2, 10.4, "I took the whole thing apart, I watched like four videos, I even bought a new switch."]
]
```

Six voices are described in [`voices.json`](voices.json). Add your own there, or write a description after `--voice`.

## What I learned making it

- **One script, one take.** The person changes a little every time, so lines from different takes sound like different people.
- **Asking the voice to "talk fast" does not shorten its pauses.** Cutting them does.
- **How much the pitch moves says a lot.** I measured one real TikTok narrator at 2.7 semitones, and the take I ended up using was 2.7 as well. So the script prefers takes between 2.4 and 3.0. That is a rule of thumb from one narrator and about twenty takes, not science.
- **Whisper's word times are a little off.** Cutting exactly there clips words, so the cuts for all lines are chosen together, in real pauses.

## Limits

- Fitting and word checking only work in English. `speak.py` also speaks German, French, Spanish, Italian, Portuguese, Russian, Japanese, Korean and Chinese, but does not check those.
- The voices are invented. There is no voice cloning, on purpose.
- Many platforms want AI voices labelled. On TikTok, turn on "AI-generated".

## Tests

```bash
python -m unittest discover tests
```

They need no graphics card and no models.

## Credits and licence

The code is [MIT](LICENSE). I built it together with Claude Code, for a video I was making.

It downloads, and does not include: [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) by the Qwen team (Apache 2.0) and [Whisper](https://github.com/ggml-org/whisper.cpp) by OpenAI, in the whisper.cpp format (MIT).
