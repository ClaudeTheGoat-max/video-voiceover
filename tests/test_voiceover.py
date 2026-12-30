"""Run with: python -m unittest discover tests

Needs numpy, soundfile and librosa, but no graphics card and no models: Whisper's answer is written by
hand, and tones stand in for a voice. Tests that need ffmpeg are skipped where it is missing."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import common  # noqa: E402
import fit  # noqa: E402
import mix  # noqa: E402
import settings  # noqa: E402
import speak  # noqa: E402

RATE = common.SAMPLE_RATE
needs_ffmpeg = unittest.skipUnless(settings.find_ffmpeg(), "ffmpeg is not installed")


def recording(*parts):
    """A fake voice: ("tone" or "rest", seconds), one after the other."""
    sounds = []
    for kind, seconds in parts:
        t = np.arange(int(seconds * RATE)) / RATE
        sounds.append(0.3 * np.sin(2 * np.pi * 150 * t) if kind == "tone" else np.zeros(len(t)))
    return np.concatenate(sounds)


def longest_silence(audio):
    return max((end - start for start, end in fit.find_pauses(audio)), default=0) / RATE


class Words(unittest.TestCase):
    def test_punctuation_case_and_curly_apostrophes_do_not_matter(self):
        self.assertEqual(common.words("So, It\u2019s ON."), ["so", "it's", "on"])

    def test_misheard_names_only_the_differences(self):
        self.assertEqual(common.misheard("I kinda like it", "I kind of like it."), ["kinda -> kind of"])
        self.assertEqual(common.misheard("Not the best day.", "not the best day"), [])
        self.assertEqual(common.misheard("It works", "It uh works"), ["(nothing) -> uh"])

    def test_subtitles_become_words_with_times(self):
        text = "1\n00:00:01,500 --> 00:00:01,900\n Hello,\n\n2\n00:01:02,000 --> 00:01:02,250\n world.\n"
        self.assertEqual(common.parse_srt(text), [("hello", 1.5, 1.9), ("world", 62.0, 62.25)])


class Pauses(unittest.TestCase):
    def test_long_pause_is_shortened_and_short_one_is_left_alone(self):
        audio = recording(("tone", 1), ("rest", 0.9), ("tone", 1), ("rest", 0.12), ("tone", 1))
        result = fit.shorten_pauses(audio, 0.20)
        self.assertAlmostEqual(longest_silence(result), 0.20, delta=0.03)
        self.assertAlmostEqual(len(audio) - len(result), 0.7 * RATE, delta=0.03 * RATE)

    def test_nothing_to_shorten_changes_nothing(self):
        audio = recording(("tone", 1), ("rest", 0.1), ("tone", 1))
        np.testing.assert_array_equal(fit.shorten_pauses(audio, 0.20), audio)


class Cuts(unittest.TestCase):
    lines = [[0, 2, "one two three"], [2, 4, "four five six"], [4, 6, "seven eight nine"]]

    def test_long_pause_near_the_change_wins_over_a_short_one_right_on_it(self):
        pauses = [(int(a * RATE), int(b * RATE)) for a, b in ((0.95, 1.02), (1.1, 1.7), (2.8, 3.4))]
        cuts = fit.choose_cuts(self.lines, [1.0, 3.0], pauses)
        self.assertEqual([round(cut / RATE, 2) for cut in cuts], [0, 1.4, 3.1])

    def test_two_lines_never_share_a_pause(self):
        pauses = [(int(a * RATE), int(b * RATE)) for a, b in ((1.0, 1.6), (2.1, 2.2))]
        cuts = fit.choose_cuts(self.lines, [1.3, 1.9], pauses)
        self.assertEqual([round(cut / RATE, 2) for cut in cuts], [0, 1.3, 2.15])

    def test_line_without_a_pause_after_it_is_named(self):
        with self.assertRaisesRegex(SystemExit, "one two three"):
            fit.choose_cuts(self.lines, [1.0, 3.0], [(int(4.5 * RATE), int(5 * RATE))])

    def test_changes_follow_whisper_even_with_a_misheard_word(self):
        heard = [("one", 0.0, 0.3), ("two", 0.3, 0.6), ("tree", 0.6, 0.9), ("four", 1.5, 1.8), ("five", 1.8, 2.1),
                 ("six", 2.1, 2.4), ("seven", 3.0, 3.3), ("eight", 3.3, 3.6), ("nine", 3.6, 3.9)]
        self.assertEqual(fit.line_changes(self.lines, heard), [1.5, 2.7])


class Fit(unittest.TestCase):
    lines = [[0.5, 2.5, "one two three"], [4.0, 6.0, "four five six"]]
    heard = [("one", 0.1, 0.4), ("two", 0.4, 0.8), ("three", 0.8, 1.2),
             ("four", 2.0, 2.4), ("five", 2.4, 2.8), ("six", 2.8, 3.2)]

    def fitted(self, lines=None, length=7.0, **options):
        audio = recording(("rest", 0.1), ("tone", 1.1), ("rest", 0.8), ("tone", 1.2), ("rest", 0.2))
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(fit, "hear_words", return_value=self.heard):
            take = Path(folder) / "take.wav"
            sf.write(take, audio[::2], RATE // 2)
            return fit.fit(take, lines or self.lines, length, **options)

    def test_lines_start_when_asked_and_the_track_is_as_long_as_the_video(self):
        track, report = self.fitted()
        self.assertEqual(len(track), 7 * RATE)
        self.assertEqual([line["start"] for line in report], [0.5, 4.0])
        self.assertTrue(all(line["fits"] for line in report))
        self.assertLess(np.abs(track[:int(0.45 * RATE)]).max(), 1e-6)
        self.assertLess(np.abs(track[int(2.0 * RATE):int(3.9 * RATE)]).max(), 1e-6)
        self.assertGreater(np.abs(track[int(4.2 * RATE):int(5.0 * RATE)]).max(), 0.2)

    def test_line_that_runs_over_pushes_the_next_one_instead_of_overlapping(self):
        _, report = self.fitted([[0.5, 1.9, "one two three"], [1.0, 4.0, "four five six"]])
        self.assertGreaterEqual(report[1]["start"], report[0]["end"])

    @needs_ffmpeg
    def test_too_long_line_is_reported_and_speed_has_a_limit(self):
        with mock.patch.object(fit, "speed_up", side_effect=lambda audio, factor: audio):
            _, report = self.fitted([[0.5, 1.0, "one two three"], [4.0, 6.0, "four five six"]])
        self.assertFalse(report[0]["fits"])
        self.assertEqual(report[0]["speed"], 1.10)

    def test_impossible_plans_stop_with_a_reason(self):
        for lines, reason in (([], "no lines"), ([[0, 1, "..."]], "no words"), ([[2, 1, "hi"]], "do not fit"),
                              ([[0, 9, "hi"]], "do not fit"), ([[3, 4, "hi"], [1, 2, "you"]], "order")):
            with self.subTest(reason), self.assertRaisesRegex(SystemExit, reason):
                fit.check_lines(lines, 7)

    def test_resampling_keeps_the_tone(self):
        t = np.arange(24000) / 24000
        result = fit.resample(np.sin(2 * np.pi * 440 * t), 24000)
        self.assertEqual(len(result), RATE)
        self.assertEqual(int(np.abs(np.fft.rfft(result)).argmax()), 440)
        self.assertAlmostEqual(np.abs(result).max(), 1, places=2)


class Speak(unittest.TestCase):
    def test_measure_finds_pitch_pause_and_pace(self):
        audio = recording(("rest", 0.3), ("tone", 1.5), ("rest", 0.5), ("tone", 1.5), ("rest", 0.3)).astype("float32")
        result = speak.measure(audio[::2], RATE // 2, "one two three four five six seven")
        self.assertAlmostEqual(result["pitch_hz"], 150, delta=3)
        self.assertEqual(len(result["pauses"]), 1)
        self.assertAlmostEqual(result["pauses"][0], 0.5, delta=0.06)
        self.assertAlmostEqual(result["words_per_second"], 2.0, delta=0.1)

    def test_rank_puts_understood_and_natural_takes_first(self):
        t = {"flat": ([], 1.5), "good": ([], 2.6), "wrong": (["a -> b"], 2.6), "acted": (None, 3.4)}
        takes = {name: {"misheard": wrong, "pitch_spread": spread} for name, (wrong, spread) in t.items()}
        self.assertEqual(speak.rank(takes), ["good", "acted", "flat", "wrong"])

    def test_long_text_gets_more_steps_up_to_the_limit(self):
        self.assertLess(speak.step_limit("hi"), speak.step_limit("word " * 100))
        self.assertEqual(speak.step_limit("word " * 5000), 4096)


class Mix(unittest.TestCase):
    voice = recording(("rest", 2), ("tone", 2), ("rest", 3))

    def level(self, audio, start, end):
        return 20 * np.log10(mix.rms(audio[int(start * RATE):int(end * RATE)]))

    def test_music_goes_down_under_the_voice_and_comes_back(self):
        noise = np.random.default_rng(1).normal(0, 0.1, (len(self.voice), 2))
        bed = mix.mix(self.voice, noise) - self.voice[:, None]
        voice = self.level(self.voice, 2.2, 3.8)
        self.assertAlmostEqual(voice - self.level(bed, 2.3, 3.7), 10, delta=0.7)
        self.assertAlmostEqual(voice - self.level(bed, 5.0, 6.0), 2, delta=0.7)
        self.assertAlmostEqual(float(np.abs(bed[-1]).max()), 0, places=6)

    def test_short_music_is_no_problem_and_a_silent_voice_is(self):
        self.assertEqual(mix.mix(self.voice, np.ones((RATE, 2)) * 0.1).shape, (len(self.voice), 2))
        with self.assertRaisesRegex(SystemExit, "silent"):
            mix.mix(np.zeros(RATE), np.zeros((RATE, 2)))

    @needs_ffmpeg
    def test_finished_file_has_the_right_loudness_and_length(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "out.wav"
            mix.finish(np.repeat(self.voice[:, None], 2, 1) * 0.1, out)
            self.assertAlmostEqual(mix.loudness(out), -14, delta=0.7)
            self.assertAlmostEqual(sf.info(out).duration, 7, delta=0.02)


class Programs(unittest.TestCase):
    def test_program_in_the_current_folder_is_never_used(self):
        name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
        before = os.getcwd()
        with tempfile.TemporaryDirectory() as folder:
            planted, installed = Path(folder, "videos"), Path(folder, "programs")
            for place in (planted, installed):
                place.mkdir()
                (place / name).write_bytes(b"")
                (place / name).chmod(0o755)
            os.chdir(planted)
            try:
                path = os.pathsep.join(["", ".", str(planted), str(installed)])
                with mock.patch.dict(os.environ, {"PATH": path, "FFMPEG": ""}):
                    self.assertEqual(settings.find_ffmpeg(), str(installed / name))
                with mock.patch.dict(os.environ, {"PATH": str(planted), "FFMPEG": ""}):
                    self.assertIsNone(settings.find_ffmpeg())
                with mock.patch.dict(os.environ, {"FFMPEG": name}), self.assertRaisesRegex(SystemExit, "full path"):
                    settings.find_ffmpeg()
            finally:
                os.chdir(before)


class Files(unittest.TestCase):
    def test_example_lines_are_the_example_script(self):
        lines = json.loads((ROOT / "examples" / "lines.json").read_text("utf8"))
        script = (ROOT / "examples" / "script.txt").read_text("utf8")
        self.assertEqual(common.misheard(script, " ".join(text for _, _, text in lines)), [])
        fit.check_lines(lines, 18)

    def test_voices_are_described_in_words(self):
        self.assertTrue(all(len(common.words(text)) > 15 for text in speak.load_voices().values()))

    def test_skill_header(self):
        head = (ROOT / "SKILL.md").read_text("utf8").split("---")[1]
        self.assertIn("name: video-voiceover", head)
        self.assertLess(len(head), 1100)


if __name__ == "__main__":
    unittest.main()
