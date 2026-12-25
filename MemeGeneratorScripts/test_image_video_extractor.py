"""
Tests for image_video_extractor1.0py.py.

Run from the MemeGeneratorScripts folder with either:

    python -m unittest -v test_image_video_extractor
    python -m pytest -v test_image_video_extractor.py

Test groups:
    - Pure helpers (tag normalization, IDs, job validation, timestamps). No
      external tools needed.
    - Catalog and jobs file handling. Uses temporary files only.
    - ffmpeg / ffprobe tests. Skipped automatically if the tools are missing,
      or if libx264 is not compiled into ffmpeg (for clip extraction).
    - End-to-end pipeline test. Replaces the YouTube download with a local
      generated video, so no network is needed.
    - Live YouTube test. Only runs when SOAKINGARRI_LIVE_TESTS=1 is set.

The module writes to SOAKINGARRI_BASE when it is imported, so this file points
that variable at a temporary directory before importing it. Your real data
folder is never touched.
"""

import importlib.util
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

# ------------------------------------------------------------------
# Import the script under test from its odd filename, using a temp base dir
# ------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
_TEST_BASE = tempfile.mkdtemp(prefix="sg_extractor_test_")
os.environ["SOAKINGARRI_BASE"] = _TEST_BASE

_SPEC = importlib.util.spec_from_file_location(
    "image_video_extractor", _HERE / "image_video_extractor1.0.py"
)
extractor = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(extractor)

import atexit
atexit.register(shutil.rmtree, _TEST_BASE, ignore_errors=True)

HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
HAS_YTDLP = bool(shutil.which("yt-dlp"))


def _ffmpeg_has_encoder(name: str) -> bool:
    """Return True if ffmpeg lists the given encoder."""
    if not HAS_FFMPEG:
        return False
    out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
    return f" {name} " in out


HAS_LIBX264 = _ffmpeg_has_encoder("libx264")


def make_sample_video(path: Path, seconds: float = 4.0) -> Path:
    """
    Generate a small test video with ffmpeg's test pattern and a sine tone.

    Uses the mpeg4 encoder, which is always available, so this works even on
    builds without libx264.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", f"testsrc=duration={seconds}:size=160x120:rate=10",
         "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
         "-c:v", "mpeg4", "-c:a", "aac", "-shortest", str(path)],
        check=True,
    )
    return path


class TempDirsMixin:
    """Points the module's output folders at a fresh temp directory per test."""

    def setUp(self):
        self._tmp = Path(tempfile.mkdtemp(prefix="sg_case_"))
        self.video_dir = self._tmp / "videos"
        self.image_dir = self._tmp / "images"
        self.clip_dir = self._tmp / "clips"
        self.catalog_path = self._tmp / "media_catalog.json"
        patches = [
            mock.patch.object(extractor, "IMAGE_DIR", self.image_dir),
            mock.patch.object(extractor, "CLIP_DIR", self.clip_dir),
            mock.patch.object(extractor, "MEDIA_CATALOG_PATH", self.catalog_path),
            mock.patch.object(extractor, "TEMP_VIDEO_DIR", self._tmp / "temp_full_video"),
            # Never upload from tests. S3 tests switch the bucket on themselves.
            mock.patch.object(extractor, "S3_BUCKET", ""),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(shutil.rmtree, self._tmp, True)


# ==================================================================
# Pure helpers
# ==================================================================
class TestNormalizeTags(unittest.TestCase):

    def test_scalars_become_lists_of_strings(self):
        out = extractor.normalize_tags({"polarity": "positive", "score": 3})
        self.assertEqual(out, {"polarity": ["positive"], "score": ["3"]})

    def test_lists_are_kept_and_stringified(self):
        out = extractor.normalize_tags({"tags": ["a", 2]})
        self.assertEqual(out, {"tags": ["a", "2"]})

    def test_none_values_are_dropped(self):
        self.assertEqual(extractor.normalize_tags({"x": None, "y": "1"}), {"y": ["1"]})

    def test_key_alias_is_applied(self):
        out = extractor.normalize_tags({"heirachy": "wide"})
        self.assertEqual(out, {"hierarchy": ["wide"]})

    def test_yes_place_booleans_fold_into_place_list(self):
        out = extractor.normalize_tags({"mall": "yes", "party": "no", "in_the_club": "YES"})
        # "no" is dropped without being added; "in_the_club" becomes "club"
        self.assertEqual(out, {"place": ["club", "mall"]})

    def test_place_boolean_keys_are_removed_even_when_no(self):
        out = extractor.normalize_tags({"restaurant": "no"})
        self.assertNotIn("restaurant", out)
        self.assertNotIn("place", out)

    def test_existing_place_values_are_merged(self):
        out = extractor.normalize_tags({"place": ["beach"], "mall": "yes"})
        self.assertEqual(out["place"], ["beach", "mall"])

    def test_empty_and_none_input(self):
        self.assertEqual(extractor.normalize_tags({}), {})
        self.assertEqual(extractor.normalize_tags(None), {})


class TestIsYoutubeUrl(unittest.TestCase):

    def test_recognises_youtube_hosts(self):
        self.assertTrue(extractor.is_youtube_url("https://www.youtube.com/watch?v=abc"))
        self.assertTrue(extractor.is_youtube_url("https://youtu.be/abc"))
        self.assertTrue(extractor.is_youtube_url("HTTPS://YOUTU.BE/ABC"))

    def test_rejects_other_hosts_and_blank(self):
        self.assertFalse(extractor.is_youtube_url("https://vimeo.com/123"))
        self.assertFalse(extractor.is_youtube_url(""))
        self.assertFalse(extractor.is_youtube_url(None))


class TestMakeAssetId(unittest.TestCase):

    def test_is_deterministic_sha1(self):
        a = extractor.make_asset_id("/p.jpg", {"k": ["v"]}, "u")
        b = extractor.make_asset_id("/p.jpg", {"k": ["v"]}, "u")
        self.assertEqual(a, b)
        self.assertEqual(len(a), 40)

    def test_changes_with_any_input(self):
        base = extractor.make_asset_id("/p.jpg", {"k": ["v"]}, "u")
        self.assertNotEqual(base, extractor.make_asset_id("/q.jpg", {"k": ["v"]}, "u"))
        self.assertNotEqual(base, extractor.make_asset_id("/p.jpg", {"k": ["w"]}, "u"))
        self.assertNotEqual(base, extractor.make_asset_id("/p.jpg", {"k": ["v"]}, "x"))

    def test_tag_key_order_does_not_matter(self):
        a = extractor.make_asset_id("/p", {"a": 1, "b": 2}, "")
        b = extractor.make_asset_id("/p", {"b": 2, "a": 1}, "")
        self.assertEqual(a, b)


class TestJobPrefix(unittest.TestCase):

    def test_format_and_stability(self):
        p = extractor.job_prefix({"url": "https://youtu.be/abc"})
        self.assertRegex(p, r"^sg_[0-9a-f]{10}$")
        self.assertEqual(p, extractor.job_prefix({"url": "  https://youtu.be/abc  "}))

    def test_different_urls_give_different_prefixes(self):
        self.assertNotEqual(extractor.job_prefix({"url": "https://youtu.be/a"}),
                            extractor.job_prefix({"url": "https://youtu.be/b"}))


class TestValidateJob(unittest.TestCase):

    def test_valid_positive_job_passes(self):
        extractor.validate_job({"url": "https://youtu.be/abc", "tags": {"polarity": "positive"}})

    def test_polarity_is_case_insensitive(self):
        extractor.validate_job({"url": "https://youtu.be/abc", "tags": {"polarity": " Negative "}})

    def test_missing_url_raises(self):
        with self.assertRaisesRegex(ValueError, "missing 'url'"):
            extractor.validate_job({"url": "   ", "tags": {"polarity": "positive"}})

    def test_missing_polarity_raises(self):
        with self.assertRaisesRegex(ValueError, "polarity"):
            extractor.validate_job({"url": "https://youtu.be/abc", "tags": {}})

    def test_invalid_polarity_raises(self):
        with self.assertRaisesRegex(ValueError, "polarity"):
            extractor.validate_job({"url": "https://youtu.be/abc", "tags": {"polarity": "neutral"}})

    def test_non_youtube_url_is_allowed(self):
        extractor.validate_job({"url": "https://vimeo.com/1", "tags": {"polarity": "positive"}})


class TestGenerateTimestamps(unittest.TestCase):

    def test_zero_or_negative_duration_gives_empty(self):
        self.assertEqual(extractor.generate_timestamps(0, "random"), [])
        self.assertEqual(extractor.generate_timestamps(-5, "interval"), [])

    def test_random_returns_count_sorted_within_range(self):
        ts = extractor.generate_timestamps(10.0, "random", count=20)
        self.assertEqual(len(ts), 20)
        self.assertEqual(ts, sorted(ts))
        self.assertTrue(all(0 <= t <= 10.0 for t in ts))

    def test_interval_spacing_and_upper_bound(self):
        ts = [float(t) for t in extractor.generate_timestamps(30.0, "interval", interval=10)]
        self.assertEqual(ts, [0.0, 10.0, 20.0])

    def test_interval_ignores_count(self):
        ts = extractor.generate_timestamps(10.0, "interval", count=99, interval=5)
        self.assertEqual(len(ts), 2)

    def test_custom_is_sorted_copy(self):
        self.assertEqual(extractor.generate_timestamps(10.0, "custom", custom=[7, 1.5]), [1.5, 7])

    def test_custom_without_values_is_empty(self):
        self.assertEqual(extractor.generate_timestamps(10.0, "custom"), [])

    def test_invalid_mode_raises(self):
        with self.assertRaisesRegex(ValueError, "Invalid mode"):
            extractor.generate_timestamps(10.0, "bogus")


class TestLanczosFilter(unittest.TestCase):

    def test_filter_string(self):
        self.assertEqual(extractor.lanczos_filter(2), "scale=iw*2:ih*2:flags=lanczos")
        self.assertEqual(extractor.lanczos_filter(4), "scale=iw*4:ih*4:flags=lanczos")

    def test_factor_below_one_raises(self):
        with self.assertRaisesRegex(ValueError, ">= 1"):
            extractor.lanczos_filter(0)


class TestEnsureToolsAvailable(unittest.TestCase):

    def test_missing_tool_raises_runtime_error_naming_it(self):
        def fake_run(cmd, check=True):
            if cmd[0] == "ffmpeg":
                raise FileNotFoundError("no ffmpeg")
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with mock.patch.object(extractor, "run", side_effect=fake_run):
            with self.assertRaisesRegex(RuntimeError, "'ffmpeg'"):
                extractor.ensure_tools_available()

    def test_all_present_is_silent(self):
        with mock.patch.object(extractor, "run",
                               return_value=subprocess.CompletedProcess([], 0, "", "")):
            extractor.ensure_tools_available()


# ==================================================================
# Catalog and jobs file
# ==================================================================
class TestCatalog(TempDirsMixin, unittest.TestCase):

    def test_load_missing_catalog_returns_empty_structure(self):
        self.assertEqual(extractor.load_catalog(), {"version": "1.0", "assets": []})

    def test_save_then_load_round_trip(self):
        catalog = {"assets": [{"asset_id": "x"}]}
        extractor.save_catalog(catalog)
        loaded = extractor.load_catalog()
        self.assertEqual(loaded["assets"], [{"asset_id": "x"}])
        self.assertEqual(loaded["version"], "1.0")
        self.assertIsInstance(loaded["updated_at"], int)

    def test_add_assets_skips_missing_files_and_duplicates(self):
        real = self.image_dir / "a.jpg"
        real.parent.mkdir(parents=True, exist_ok=True)
        real.write_bytes(b"x")
        missing = self.image_dir / "nope.jpg"

        catalog = {"assets": []}
        added = extractor.add_assets_to_catalog(catalog, [real, missing], "image",
                                                {"polarity": "positive"}, "https://youtu.be/a")
        self.assertEqual(added, 1)

        again = extractor.add_assets_to_catalog(catalog, [real], "image",
                                                {"polarity": "positive"}, "https://youtu.be/a")
        self.assertEqual(again, 0)
        self.assertEqual(len(catalog["assets"]), 1)

    def test_added_asset_has_expected_fields(self):
        real = self.image_dir / "b.jpg"
        real.parent.mkdir(parents=True, exist_ok=True)
        real.write_bytes(b"x")
        catalog = {"assets": []}
        extractor.add_assets_to_catalog(catalog, [real], "image",
                                        {"polarity": "negative", "mall": "yes"},
                                        "https://youtu.be/b", extra_meta={"job_index": 3})
        asset = catalog["assets"][0]
        self.assertEqual(asset["kind"], "image")
        self.assertEqual(asset["path"], str(real.resolve()))
        self.assertEqual(asset["tags"], {"polarity": ["negative"], "place": ["mall"]})
        self.assertEqual(asset["source_url"], "https://youtu.be/b")
        self.assertEqual(asset["job_index"], 3)
        self.assertEqual(len(asset["asset_id"]), 40)


class TestReadJobs(TempDirsMixin, unittest.TestCase):

    def test_reads_one_object_per_line_and_skips_blanks(self):
        jobs_file = self.video_dir.parent / "jobs.jsonl"
        jobs_file.parent.mkdir(parents=True, exist_ok=True)
        jobs_file.write_text(
            '{"url": "https://youtu.be/a", "tags": {"polarity": "positive"}}\n'
            "\n"
            '{"url": "https://youtu.be/b", "tags": {"polarity": "negative"}}\n',
            encoding="utf-8",
        )
        jobs = extractor.read_jobs(jobs_file)
        self.assertEqual([j["url"] for j in jobs], ["https://youtu.be/a", "https://youtu.be/b"])

    def test_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            extractor.read_jobs(self.video_dir / "missing.jsonl")

    def test_bad_json_line_raises(self):
        jobs_file = self._tmp / "bad.jsonl"
        jobs_file.write_text("{not json}\n", encoding="utf-8")
        with self.assertRaises(ValueError):  # json.JSONDecodeError subclasses ValueError
            extractor.read_jobs(jobs_file)


# ==================================================================
# ffmpeg / ffprobe / yt-dlp
# ==================================================================
@unittest.skipUnless(HAS_FFMPEG, "ffmpeg/ffprobe not on PATH")
class TestFfmpegHelpers(TempDirsMixin, unittest.TestCase):

    def setUp(self):
        super().setUp()
        self.video = make_sample_video(self._tmp / "sample.mp4", seconds=4.0)

    def test_get_video_duration_matches_generated_length(self):
        duration = extractor.get_video_duration(self.video)
        self.assertAlmostEqual(duration, 4.0, delta=0.3)

    def test_extract_images_writes_one_jpg_per_timestamp(self):
        outs = extractor.extract_images(self.video, [0.5, 2.0], self.image_dir, "sg_test")
        self.assertEqual([p.name for p in outs], ["sg_test_frame_000.jpg", "sg_test_frame_001.jpg"])
        self.assertTrue(all(p.stat().st_size > 0 for p in outs))

    @unittest.skipUnless(HAS_LIBX264, "ffmpeg built without libx264")
    def test_extract_clips_writes_mp4_per_timestamp(self):
        outs = extractor.extract_clips(self.video, [0.5], 1.0, self.clip_dir, "sg_test")
        self.assertEqual([p.name for p in outs], ["sg_test_clip_000.mp4"])
        self.assertGreater(extractor.get_video_duration(outs[0]), 0.5)

    def test_lanczos_upscale_doubles_frame_dimensions(self):
        outs = extractor.extract_images(self.video, [1.0], self.image_dir, "sg_big",
                                        vf=extractor.lanczos_filter(2))
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "csv=p=0", str(outs[0])],
            stdout=subprocess.PIPE, text=True, check=True).stdout.strip()
        self.assertEqual(probe, "320,240")  # source is 160x120

    def test_get_video_duration_on_non_video_raises(self):
        bogus = self._tmp / "not_a_video.mp4"
        bogus.write_text("this is not a video", encoding="utf-8")
        with self.assertRaises(subprocess.CalledProcessError):
            extractor.get_video_duration(bogus)


class TestDownloadVideo(TempDirsMixin, unittest.TestCase):
    """download_video with yt-dlp mocked out, so no network is used."""

    def test_builds_hardened_command_and_returns_newest_file(self):
        def fake_run(cmd, check=True):
            # Simulate yt-dlp writing one file and printing its path (after_move:filepath)
            out = self.video_dir / "abc_Title.mp4"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"video")
            return subprocess.CompletedProcess(cmd, 0, str(out) + "\n", "")

        with mock.patch.object(extractor, "run", side_effect=fake_run) as m:
            result = extractor.download_video("https://youtu.be/abc", self.video_dir)

        cmd = m.call_args[0][0]
        self.assertEqual(cmd[0], "yt-dlp")
        self.assertIn("--no-playlist", cmd)
        self.assertIn("--remux-video", cmd)
        self.assertEqual(cmd[-1], "https://youtu.be/abc")
        self.assertEqual(result.name, "abc_Title.mp4")

    def test_no_output_file_raises(self):
        with mock.patch.object(extractor, "run",
                               return_value=subprocess.CompletedProcess([], 0, "", "")):
            with self.assertRaisesRegex(RuntimeError, "no output file"):
                extractor.download_video("https://youtu.be/abc", self.video_dir)

    def test_cookies_are_passed_when_configured(self):
        with mock.patch.object(extractor, "YTDLP_COOKIES", "/tmp/cookies.txt"), \
             mock.patch.object(extractor, "run", side_effect=self._write_one) as m:
            extractor.download_video("https://youtu.be/abc", self.video_dir)
        cmd = m.call_args[0][0]
        self.assertIn("--cookies", cmd)
        self.assertIn("/tmp/cookies.txt", cmd)

    def _write_one(self, cmd, check=True):
        self.video_dir.mkdir(parents=True, exist_ok=True)
        out = self.video_dir / "x.mp4"
        out.write_bytes(b"v")
        return subprocess.CompletedProcess(cmd, 0, str(out) + "\n", "")

    def test_returns_the_file_yt_dlp_reports_even_when_it_is_not_the_newest(self):
        """yt-dlp prints the path it used, so an older file is never mistaken for the new one."""
        self.video_dir.mkdir(parents=True, exist_ok=True)
        old = self.video_dir / "aaa_First.mp4"
        new = self.video_dir / "bbb_Second.mp4"
        old.write_bytes(b"1")
        new.write_bytes(b"2")
        os.utime(old, (1_000_000_000, 1_000_000_000))

        def skip(cmd, check=True):
            # yt-dlp: "already downloaded", writes nothing, still prints the path
            return subprocess.CompletedProcess(cmd, 0, str(old) + "\n", "")

        with mock.patch.object(extractor, "run", side_effect=skip):
            result = extractor.download_video("https://youtu.be/aaa", self.video_dir)
        self.assertEqual(result, old)

    def test_section_download_uses_range_flags_and_named_file(self):
        def fake_run(cmd, check=True):
            out = self.video_dir / "abc_1-5_Title.mp4"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"v")
            return subprocess.CompletedProcess(cmd, 0, str(out) + "\n", "")

        with mock.patch.object(extractor, "run", side_effect=fake_run) as m:
            result = extractor.download_video("https://youtu.be/abc", self.video_dir,
                                              section=(1.0, 5.0))
        cmd = m.call_args[0][0]
        i = cmd.index("--download-sections")
        self.assertEqual(cmd[i + 1], "*1-5")
        self.assertIn("--force-keyframes-at-cuts", cmd)
        out_template = cmd[cmd.index("-o") + 1]
        self.assertIn("1-5_", out_template)
        self.assertEqual(result.name, "abc_1-5_Title.mp4")

    def test_full_download_has_no_section_flags(self):
        def fake_run(cmd, check=True):
            out = self.video_dir / "abc_Title.mp4"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"v")
            return subprocess.CompletedProcess(cmd, 0, str(out) + "\n", "")

        with mock.patch.object(extractor, "run", side_effect=fake_run) as m:
            extractor.download_video("https://youtu.be/abc", self.video_dir)
        cmd = m.call_args[0][0]
        self.assertNotIn("--download-sections", cmd)


class TestProbeVideoDuration(unittest.TestCase):

    def test_parses_duration_from_metadata(self):
        with mock.patch.object(extractor, "run",
                               return_value=subprocess.CompletedProcess([], 0, "19\n", "")) as m:
            self.assertEqual(extractor.probe_video_duration("https://youtu.be/abc"), 19.0)
        self.assertIn("duration", m.call_args[0][0])

    def test_returns_none_when_duration_is_unknown(self):
        with mock.patch.object(extractor, "run",
                               return_value=subprocess.CompletedProcess([], 0, "NA\n", "")):
            self.assertIsNone(extractor.probe_video_duration("https://youtu.be/abc"))

    def test_returns_none_on_empty_output(self):
        with mock.patch.object(extractor, "run",
                               return_value=subprocess.CompletedProcess([], 0, "", "")):
            self.assertIsNone(extractor.probe_video_duration("https://youtu.be/abc"))


# ==================================================================
# End-to-end pipeline (local video stands in for the YouTube download)
# ==================================================================
@unittest.skipUnless(HAS_FFMPEG and HAS_LIBX264, "needs ffmpeg with libx264")
class TestRunExtractorJobs(TempDirsMixin, unittest.TestCase):

    def setUp(self):
        super().setUp()
        self.sample = make_sample_video(self._tmp / "source" / "sample.mp4", seconds=6.0)
        self.jobs_file = self._tmp / "jobs.jsonl"
        # No network: the sample's length stands in for yt-dlp's metadata probe
        probe = mock.patch.object(extractor, "probe_video_duration", return_value=6.0)
        probe.start()
        self.addCleanup(probe.stop)

    def _fake_download(self, url, out_dir, section=None):
        """Copy the sample video into out_dir, as yt-dlp would (ignores the section)."""
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / "fake_id_Sample.mp4"
        shutil.copy(self.sample, dest)
        return dest

    def _write_jobs(self, *jobs):
        import json
        self.jobs_file.write_text("\n".join(json.dumps(j) for j in jobs) + "\n", encoding="utf-8")

    def test_full_pipeline_extracts_frames_and_clips_and_updates_catalog(self):
        self._write_jobs({
            "url": "https://youtu.be/fake1",
            "start": 1, "end": 5,
            "tags": {"polarity": "positive", "mall": "yes"},
            "frames": True, "frame_mode": "interval", "frame_interval": 2,
            "clips": True, "clip_mode": "random", "clip_count": 2, "clip_length": 1,
        })
        with mock.patch.object(extractor, "download_video", side_effect=self._fake_download):
            report = extractor.run_extractor_jobs(self.jobs_file)

        self.assertEqual(report["jobs_total"], 1)
        self.assertEqual(report["jobs_ok"], 1)
        self.assertEqual(report["jobs_failed"], 0)
        self.assertGreater(report["assets_added"], 0)

        catalog = extractor.load_catalog()
        kinds = {a["kind"] for a in catalog["assets"]}
        self.assertEqual(kinds, {"image", "video"})
        for asset in catalog["assets"]:
            self.assertTrue(Path(asset["path"]).exists())
            self.assertEqual(asset["tags"]["place"], ["mall"])
            self.assertEqual(asset["range_start"], 1.0)
            self.assertEqual(asset["range_end"], 5.0)

    def test_bad_job_is_counted_as_failed_and_run_continues(self):
        self._write_jobs(
            {"url": "", "tags": {"polarity": "positive"}},                  # invalid: no url
            {"url": "https://youtu.be/fake2", "tags": {"polarity": "negative"},
             "frames": True, "frame_mode": "interval", "frame_interval": 3,
             "clips": False},
        )
        with mock.patch.object(extractor, "download_video", side_effect=self._fake_download):
            report = extractor.run_extractor_jobs(self.jobs_file)
        self.assertEqual(report["jobs_total"], 2)
        self.assertEqual(report["jobs_ok"], 1)
        self.assertEqual(report["jobs_failed"], 1)

    def test_invalid_range_fails_the_job(self):
        self._write_jobs({
            "url": "https://youtu.be/fake3", "start": 10, "end": 2,
            "tags": {"polarity": "positive"},
        })
        with mock.patch.object(extractor, "download_video", side_effect=self._fake_download):
            report = extractor.run_extractor_jobs(self.jobs_file)
        self.assertEqual(report["jobs_failed"], 1)
        self.assertEqual(report["assets_added"], 0)

    def test_lanczos_job_option_upscales_output_frames(self):
        self._write_jobs({
            "url": "https://youtu.be/fake5", "tags": {"polarity": "positive"},
            "frames": True, "frame_mode": "interval", "frame_interval": 3,
            "clips": False, "upscale": "lanczos", "upscale_factor": 2,
        })
        with mock.patch.object(extractor, "download_video", side_effect=self._fake_download):
            report = extractor.run_extractor_jobs(self.jobs_file)
        self.assertEqual(report["jobs_ok"], 1)
        frame = Path(extractor.load_catalog()["assets"][0]["path"])
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "csv=p=0", str(frame)],
            stdout=subprocess.PIPE, text=True, check=True).stdout.strip()
        self.assertEqual(probe, "320,240")

    def test_unknown_upscale_option_fails_the_job(self):
        self._write_jobs({
            "url": "https://youtu.be/fake6", "tags": {"polarity": "positive"},
            "upscale": "bogus",
        })
        with mock.patch.object(extractor, "download_video", side_effect=self._fake_download):
            report = extractor.run_extractor_jobs(self.jobs_file)
        self.assertEqual(report["jobs_failed"], 1)



    def test_pipeline_requests_only_the_wanted_section(self):
        self._write_jobs({
            "url": "https://youtu.be/fake9", "start": 1, "end": 4,
            "tags": {"polarity": "positive"},
            "frames": True, "frame_mode": "interval", "frame_interval": 1,
            "clips": False,
        })
        with mock.patch.object(extractor, "download_video", side_effect=self._fake_download) as dl:
            report = extractor.run_extractor_jobs(self.jobs_file)
        self.assertEqual(report["jobs_ok"], 1)
        self.assertEqual(dl.call_args.kwargs["section"], (1.0, 4.0))

    def test_end_is_clamped_to_video_duration(self):
        self._write_jobs({
            "url": "https://youtu.be/fake4", "start": 0, "end": 9999,
            "tags": {"polarity": "positive"},
            "frames": True, "frame_mode": "interval", "frame_interval": 3,
            "clips": False,
        })
        with mock.patch.object(extractor, "download_video", side_effect=self._fake_download):
            extractor.run_extractor_jobs(self.jobs_file)
        catalog = extractor.load_catalog()
        self.assertTrue(catalog["assets"])
        self.assertLessEqual(catalog["assets"][0]["range_end"], 6.0 + 0.5)


ESRGAN_READY = (
    Path(extractor.ESRGAN_PYTHON).exists()
    and extractor.ESRGAN_WEIGHTS.exists()
    and extractor.ESRGAN_HELPER.exists()
)


@unittest.skipUnless(ESRGAN_READY, "Real-ESRGAN venv or weights not found")
class TestS3Upload(TempDirsMixin, unittest.TestCase):
    """S3 upload with boto3 mocked. No AWS calls are made."""

    def setUp(self):
        super().setUp()
        # Fixture lives outside the image folder so the cleanup assertions see only pipeline output
        self.frame = self._tmp / "fixture" / "sg_test_frame_000.jpg"
        self.frame.parent.mkdir(parents=True, exist_ok=True)
        self.frame.write_bytes(b"jpeg-bytes")

    def test_no_bucket_means_no_upload(self):
        with mock.patch.object(extractor, "S3_BUCKET", ""), \
             mock.patch("boto3.client") as client:
            self.assertEqual(extractor.upload_outputs_to_s3([self.frame], "images"), {})
        client.assert_not_called()

    def test_uploads_with_prefix_content_type_and_returns_uris(self):
        s3 = mock.MagicMock()
        with mock.patch.object(extractor, "S3_BUCKET", "test-bucket"), \
             mock.patch.dict(extractor.S3_PREFIXES, {"images": "images/"}), \
             mock.patch("boto3.client", return_value=s3):
            uris = extractor.upload_outputs_to_s3([self.frame], "images")
        s3.upload_file.assert_called_once()
        args, kwargs = s3.upload_file.call_args
        self.assertEqual(args, (str(self.frame), "test-bucket",
                                "images/sg_test_frame_000.jpg"))
        self.assertEqual(kwargs["ExtraArgs"], {"ContentType": "image/jpeg"})
        self.assertEqual(uris, {str(self.frame.resolve()):
                                "s3://test-bucket/images/sg_test_frame_000.jpg"})

    def test_missing_files_are_skipped(self):
        s3 = mock.MagicMock()
        with mock.patch.object(extractor, "S3_BUCKET", "test-bucket"), \
             mock.patch("boto3.client", return_value=s3):
            uris = extractor.upload_outputs_to_s3([self.image_dir / "nope.jpg"], "images")
        self.assertEqual(uris, {})
        s3.upload_file.assert_not_called()

    def test_pipeline_records_s3_uri_on_each_asset(self):
        sample = make_sample_video(self._tmp / "source.mp4", seconds=3.0)
        jobs = self._tmp / "jobs.jsonl"
        import json
        jobs.write_text(json.dumps({
            "url": "https://youtu.be/s3job", "tags": {"polarity": "positive"},
            "frames": True, "frame_mode": "interval", "frame_interval": 1,
            "clips": False,
        }) + "\n", encoding="utf-8")

        def fake_download(url, out_dir, section=None):
            out_dir.mkdir(parents=True, exist_ok=True)
            dest = out_dir / "fake_Sample.mp4"
            shutil.copy(sample, dest)
            return dest

        s3 = mock.MagicMock()
        with mock.patch.object(extractor, "probe_video_duration", return_value=3.0), \
             mock.patch.object(extractor, "download_video", side_effect=fake_download), \
             mock.patch.object(extractor, "S3_BUCKET", "test-bucket"), \
             mock.patch("boto3.client", return_value=s3):
            report = extractor.run_extractor_jobs(jobs)

        self.assertEqual(report["jobs_ok"], 1)
        self.assertGreater(s3.upload_file.call_count, 0)
        assets = extractor.load_catalog()["assets"]
        self.assertTrue(assets)
        for asset in assets:
            folder = "images/" if asset["kind"] == "image" else "clips/"
            self.assertTrue(asset["s3_uri"].startswith(f"s3://test-bucket/{folder}"))
        # local temp copies are deleted once they are in S3
        self.assertEqual(list(self._tmp.rglob("fake_Sample.mp4")), [])
        self.assertEqual(list(self.image_dir.glob("*.jpg")), [])

    def test_local_files_are_kept_when_uploads_are_off(self):
        sample = make_sample_video(self._tmp / "source.mp4", seconds=3.0)
        jobs = self._tmp / "jobs.jsonl"
        import json
        jobs.write_text(json.dumps({
            "url": "https://youtu.be/keep", "tags": {"polarity": "positive"},
            "frames": True, "frame_mode": "interval", "frame_interval": 1,
            "clips": False,
        }) + "\n", encoding="utf-8")

        def fake_download(url, out_dir, section=None):
            out_dir.mkdir(parents=True, exist_ok=True)
            dest = out_dir / "fake_Sample.mp4"
            shutil.copy(sample, dest)
            return dest

        with mock.patch.object(extractor, "probe_video_duration", return_value=3.0), \
             mock.patch.object(extractor, "download_video", side_effect=fake_download), \
             mock.patch.object(extractor, "S3_BUCKET", ""):
            report = extractor.run_extractor_jobs(jobs)
        self.assertEqual(report["jobs_ok"], 1)
        self.assertEqual(list(self._tmp.rglob("fake_Sample.mp4")), [])  # source never kept
        self.assertTrue(list(self.image_dir.glob("*.jpg")))


class TestEsrganUpscale(TempDirsMixin, unittest.TestCase):

    def test_upscale_esrgan_doubles_image_size_in_place(self):
        src = self.image_dir / "frame.jpg"
        src.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                        "-f", "lavfi", "-i", "testsrc=size=160x120:rate=1",
                        "-frames:v", "1", str(src)], check=True)
        extractor.upscale_esrgan([src], 2)
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "csv=p=0", str(src)],
            stdout=subprocess.PIPE, text=True, check=True).stdout.strip()
        self.assertEqual(probe, "320,240")

    def test_extract_clips_esrgan_upscales_and_mutes_clips(self):
        sample = make_sample_video(self._tmp / "source.mp4", seconds=3.0)
        outs = extractor.extract_clips_esrgan(sample, [0.5], 1.0, self.clip_dir, "sg_esr", 2)
        self.assertEqual([p.name for p in outs], ["sg_esr_clip_000.mp4"])
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "csv=p=0", str(outs[0])],
            stdout=subprocess.PIPE, text=True, check=True).stdout.strip()
        self.assertEqual(probe, "320,240")
        audio = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
             "stream=codec_type", "-of", "csv=p=0", str(outs[0])],
            stdout=subprocess.PIPE, text=True, check=True).stdout.strip()
        self.assertEqual(audio, "")  # clips are muted: no audio stream
        self.assertAlmostEqual(extractor.get_video_duration(outs[0]), 1.0, delta=0.3)
        # work folders are cleaned up
        self.assertEqual([p for p in self.clip_dir.iterdir() if p.name.startswith("_work")], [])

    def test_end_to_end_esrgan_job_on_frames_and_clips(self):
        sample = make_sample_video(self._tmp / "source.mp4", seconds=3.0)
        jobs = self._tmp / "jobs.jsonl"
        import json
        jobs.write_text(json.dumps({
            "url": "https://youtu.be/fake8", "tags": {"polarity": "positive"},
            "frames": True, "frame_mode": "interval", "frame_interval": 2,
            "clips": True, "clip_mode": "random", "clip_count": 1, "clip_length": 1,
            "upscale": "esrgan", "upscale_factor": 2,
        }) + "\n", encoding="utf-8")

        def fake_download(url, out_dir, section=None):
            out_dir.mkdir(parents=True, exist_ok=True)
            dest = out_dir / "fake_Sample.mp4"
            shutil.copy(sample, dest)
            return dest

        with mock.patch.object(extractor, "probe_video_duration", return_value=3.0), \
             mock.patch.object(extractor, "download_video", side_effect=fake_download):
            report = extractor.run_extractor_jobs(jobs)
        self.assertEqual(report["jobs_ok"], 1)
        self.assertEqual(report["jobs_failed"], 0)

# ==================================================================
# Live YouTube check (network + current yt-dlp required)
# ==================================================================
@unittest.skipUnless(
    os.getenv("SOAKINGARRI_LIVE_TESTS") == "1" and HAS_FFMPEG and HAS_YTDLP,
    "set SOAKINGARRI_LIVE_TESTS=1 and install yt-dlp + ffmpeg to run",
)
class TestLiveYouTube(TempDirsMixin, unittest.TestCase):

    def test_download_real_short_video(self):
        url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"  # "Me at the zoo", 19 s
        path = extractor.download_video(url, self.video_dir)
        self.assertTrue(path.exists())
        self.assertGreater(extractor.get_video_duration(path), 10)

    def test_probe_and_download_only_a_section(self):
        url = "https://www.youtube.com/watch?v=jNQXAC9IVRw"
        self.assertAlmostEqual(extractor.probe_video_duration(url), 19.0, delta=1.0)
        path = extractor.download_video(url, self.video_dir, section=(2.0, 5.0))
        self.assertTrue(path.exists())
        self.assertAlmostEqual(extractor.get_video_duration(path), 3.0, delta=0.6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
