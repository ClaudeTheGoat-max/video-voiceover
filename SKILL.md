---
name: video-voiceover
description: Make a human-sounding voiceover and fit it to a video, free and offline, on a PC with an NVIDIA graphics card. Uses Qwen3-TTS with a voice described in words (no voice cloning), puts every line at its scene, shortens the pauses, checks that every word is understood, and mixes in music. Use when the user wants a voiceover, narration or text-to-speech for a video, wants a voice to sound less like AI, or wants a voice to match a video's scenes.
---

# Video voiceover

`SKILL` below is the folder of this file. `PY` is `SKILL/.venv/Scripts/python.exe` on Windows and `SKILL/.venv/bin/python` on Linux.

## Before the first use
1. Run `python SKILL/scripts/install.py --check` with any Python 3.11-3.13.
2. If something is missing, tell the user what will be downloaded and from where (Python packages from PyPI and pytorch.org, 3.5 GB; the voice model Qwen3-TTS from Hugging Face, 4.3 GB; the Whisper model from Hugging Face, 148 MB) and wait for a yes. Then run it without `--check`.
3. ffmpeg must have the `whisper` and `rubberband` filters (on Windows: `winget install Gyan.FFmpeg`). The user installs it, or says yes to it.

## Steps
1. **Look at the video first.** Note when each scene starts and ends. One line per scene is plenty; leave gaps.
2. **Write for the ear.** Contractions, everyday words, one thought running into the next, a "so" or "yeah" where a person would say it. No slogans. About 3 words per second.
3. **Make several takes in one go:**
   `PY SKILL/scripts/speak.py --file script.txt --voice dry-humour --voice casual-guy --takes 3 --out takes`
   `--voice` is a name from `voices.json` or a description in words. The person changes a little between takes, so say the whole script in ONE take and never join lines from different takes.
4. **Pick a take by its numbers.** You cannot hear. `speak.py` ends with the best ones: nothing misheard, and a pitch spread of about 2.4-3.0. Much lower is usually flat, much higher usually acted. "kinda -> kind of" and odd spellings of a brand name are fine.
5. **Fit it to the video.** Write `lines.json`: `[[earliest_start, latest_end, "words of the line"], ...]`, in spoken order, together the whole script. Then
   `PY SKILL/scripts/fit.py takes/TAKE.wav lines.json voice.wav VIDEO_SECONDS`
   If it says a line is too long, use another take, fewer words or more room.
6. **Add music and the picture:** `PY SKILL/scripts/mix.py voice.wav music.mp3 out.mp4 --video video.mp4`. Without `--video` it writes only the sound.
7. **Let the user judge by ear.** Give one finished video and two or three other voices to compare. Say that you picked by numbers.

## Rules
- Never imitate a real person's voice. This model only makes invented voices; do not describe a real person to it.
- Remind the user to turn on the "AI-generated" label where the platform asks for it (TikTok does for realistic voices).
- Only English is checked by Whisper. In other languages `speak.py` works but does not check the words, and `fit.py` cannot find the lines.
- Messages about SoX and flash-attn can be ignored.
- On Windows, start modules with `python -m`. If Smart App Control blocks a package, use an older release of that package. Do not turn the protection off.
