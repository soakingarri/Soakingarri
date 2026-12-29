"""
SoakinGarri Image/Video Extractor (ImageIdea / Reality^Context).

This script reads a JSON Lines (JSONL) file of extraction jobs. Each job names a
video URL, its tags, and the extraction settings. For every job the script:

    1. Downloads the video with ``yt-dlp`` (YouTube supported and hardened).
    2. Extracts still frames and/or short clips with ``ffmpeg``.
    3. Registers the extracted files in ``data/media_catalog.json``.

Configuration is read from the environment:

    SOAKINGARRI_BASE          Base directory for all data. Defaults to the
                              directory that contains this script.
    SOAKINGARRI_YTDLP_COOKIES Optional path to a cookies.txt file, used for
                              restricted YouTube content.
    SOAKINGARRI_S3_BUCKET     Bucket for uploading extracted images and clips.
                              Default: empty, so nothing is uploaded. Set it
                              to a bucket name, e.g. meme.images, to upload.
    SOAKINGARRI_S3_IMAGE_PREFIX  Folder inside the bucket for images. Default: images/
    SOAKINGARRI_S3_CLIP_PREFIX   Folder inside the bucket for clips. Default: clips/
    SOAKINGARRI_S3_REGION     AWS region. Default: us-east-2.

Command-line usage::

    python image_video_extractor1.0py.py jobs.jsonl

Each line of the jobs file is a JSON object. Example job::

    {"url": "https://www.youtube.com/watch?v=XXXX",
     "start": 10, "end": 60,
     "tags": {"polarity": "positive", "place": "mall"},
     "frames": true, "frame_mode": "interval", "frame_interval": 5,
     "clips": true, "clip_mode": "random", "clip_count": 8, "clip_length": 2,
     "upscale": "lanczos", "upscale_factor": 2}

Upscaling is optional. ``"upscale"`` is one of:

    "none"     Default. No resizing.
    "lanczos"  Resizes inside ffmpeg while frames and clips are written.
               Fast, no extra dependencies.
    "esrgan"   Real-ESRGAN AI upscaling for frames and clips. Much slower
               than lanczos, because every frame goes through the model.
               Runs in the separate virtualenv at ~/venvs/realesrgan
               (override with SOAKINGARRI_ESRGAN_PYTHON and
               SOAKINGARRI_ESRGAN_WEIGHTS).

External requirements: ``yt-dlp``, ``ffmpeg`` and ``ffprobe`` on PATH, plus
the ``numpy`` package.
"""

import os
import json
import time
import hashlib
import mimetypes
import random
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np

# ============================================================
# Paths and configuration
# ============================================================

SOAKINGARRI_BASE = os.getenv("SOAKINGARRI_BASE")
BASE_DIR = Path(SOAKINGARRI_BASE).resolve() if SOAKINGARRI_BASE else Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

# ImageObject = ImageIdea folder (Reality media library)
IMAGEIDEA_DIR = DATA_DIR / "meme_generator"
IMAGE_DIR = IMAGEIDEA_DIR / "images"
CLIP_DIR  = IMAGEIDEA_DIR / "clips"
# Source videos are downloaded here, one subfolder per job, and deleted when the job ends.
TEMP_VIDEO_DIR = DATA_DIR / "temp_full_video"

MEDIA_CATALOG_PATH = DATA_DIR / "media_catalog.json"

for d in (DATA_DIR, IMAGEIDEA_DIR, IMAGE_DIR, CLIP_DIR, TEMP_VIDEO_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Optional: cookies file for restricted YouTube videos (only if you need it later)
YTDLP_COOKIES = os.getenv("SOAKINGARRI_YTDLP_COOKIES", "").strip()  # path to cookies.txt

# Real-ESRGAN runs in its own virtualenv so torch stays out of the main environment.
ESRGAN_PYTHON = os.getenv("SOAKINGARRI_ESRGAN_PYTHON",
                          str(Path.home() / "venvs/realesrgan/bin/python"))
ESRGAN_WEIGHTS = Path(os.getenv("SOAKINGARRI_ESRGAN_WEIGHTS",
                                str(Path.home() / "venvs/realesrgan/weights/RealESRGAN_x4plus.pth")))
ESRGAN_HELPER = Path(__file__).resolve().parent / "esrgan_upscale.py"

# Output settings
SKIP_ESRGAN_IF_HD = True    # a job whose source is already HD is not upscaled with ESRGAN
HD_MIN_HEIGHT = 1080        # a source at least this tall counts as HD
SOCIAL_9X16_CLIPS = True    # clips are written 1080x1920 (9:16) for Reels, TikTok and Stories
SOCIAL_WIDTH, SOCIAL_HEIGHT = 1080, 1920

# S3 upload of extracted images and clips. Set SOAKINGARRI_S3_BUCKET to "" to skip uploads.
# When uploads are on, local copies (images, clips) are deleted after a successful job.
S3_BUCKET = os.getenv("SOAKINGARRI_S3_BUCKET", "").strip()  # empty = no upload (default)
S3_REGION = os.getenv("SOAKINGARRI_S3_REGION", "us-east-2").strip()

def _folder_prefix(value: str) -> str:
    """
    Normalize an S3 folder name to ``"name/"``, or ``""`` for the bucket root.

    Args:
        value: The folder name, with or without slashes.

    Returns:
        The folder with one trailing slash, or an empty string for no folder.

    Example:
        >>> _folder_prefix("images/")
        'images/'
        >>> _folder_prefix(" /clips/ ")
        'clips/'
        >>> _folder_prefix("/") == ""
        True
    """
    value = value.strip().strip("/")
    return f"{value}/" if value else ""

S3_PREFIXES = {
    "images": _folder_prefix(os.getenv("SOAKINGARRI_S3_IMAGE_PREFIX", "images/")),
    "clips": _folder_prefix(os.getenv("SOAKINGARRI_S3_CLIP_PREFIX", "clips/")),
}

# -----------------------------
# Tag normalization (match app/suggestor)
# -----------------------------
KEY_ALIASES = {"heirachy": "hierarchy"}
PLACE_BOOLEAN_KEYS = ["mall", "party", "restaurant", "in_the_club"]

def normalize_tags(tags: Dict[str, Any]) -> Dict[str, List[str]]:
    """
    Normalize a raw tag dictionary into the catalog format.

    Every value becomes a list of strings. Keys listed in ``KEY_ALIASES`` are
    renamed. ``None`` values are dropped. The boolean place keys in
    ``PLACE_BOOLEAN_KEYS`` are removed; when one is set to ``"yes"`` its name
    (``"in_the_club"`` becomes ``"club"``) is added to the ``place`` list.

    Args:
        tags: Raw tags from a job. May be ``None`` or empty.

    Returns:
        A new dictionary of ``str -> List[str]``. The ``place`` key holds a
        sorted list, and only appears when there is at least one place.

    Example:
        >>> # Doctest-style illustration (not executed by the script)
        >>> normalize_tags({"heirachy": "wide", "mall": "yes", "vibe": None})
        {'hierarchy': ['wide'], 'place': ['mall']}
    """
    out: Dict[str, List[str]] = {}
    tags = tags or {}
    for k, v in tags.items():
        k2 = KEY_ALIASES.get(k, k)
        if v is None:
            continue
        if isinstance(v, list):
            out[k2] = [str(x) for x in v]
        else:
            out[k2] = [str(v)]

    places = set(out.get("place", []))
    for k in PLACE_BOOLEAN_KEYS:
        k2 = KEY_ALIASES.get(k, k)
        if k2 in out:
            val = (out[k2][0] if out[k2] else "").lower()
            if val == "yes":
                places.add("club" if k2 == "in_the_club" else k2)
            out.pop(k2, None)
    if places:
        out["place"] = sorted(list(places))
    return out

# -----------------------------
# Catalog
# -----------------------------
def load_catalog() -> Dict[str, Any]:
    """
    Load the media catalog from ``MEDIA_CATALOG_PATH``.

    If the file does not exist yet, a new empty catalog is returned. Nothing
    is written to disk by this function.

    Returns:
        The catalog dictionary, with at least ``version`` and ``assets`` keys.

    Example:
        >>> catalog = load_catalog()
        >>> len(catalog["assets"])  # 0 on a fresh install  # doctest: +SKIP
        0
    """
    if not MEDIA_CATALOG_PATH.exists():
        return {"version": "1.0", "assets": []}
    with open(MEDIA_CATALOG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def save_catalog(catalog: Dict[str, Any]) -> None:
    """
    Write the catalog to ``MEDIA_CATALOG_PATH`` as pretty-printed JSON.

    Sets ``version`` to ``"1.0"`` if it is missing and stamps ``updated_at``
    with the current Unix time. The dictionary is modified in place.

    Args:
        catalog: The catalog dictionary to save, usually from ``load_catalog``.

    Example:
        >>> catalog = load_catalog()
        >>> save_catalog(catalog)  # writes data/media_catalog.json
    """
    catalog["version"] = catalog.get("version") or "1.0"
    catalog["updated_at"] = int(time.time())
    with open(MEDIA_CATALOG_PATH, "w", encoding="utf-8") as f:
        json.dump(catalog, f, ensure_ascii=False, indent=2)

def make_asset_id(path: str, tags: Dict[str, Any], source_url: str = "") -> str:
    """
    Build a stable, unique ID for a catalog asset.

    The ID is the SHA-1 hex digest of the path, the sorted JSON form of the
    tags, and the source URL. The same inputs always give the same ID.

    Args:
        path: Absolute path to the extracted file.
        tags: Tags attached to the asset.
        source_url: URL of the video the asset came from.

    Returns:
        A 40-character lowercase hexadecimal string.

    Example:
        >>> aid = make_asset_id("/data/frame.jpg", {"place": ["mall"]}, "https://youtu.be/XXXX")
        >>> len(aid)
        40
    """
    raw = f"{path}||{json.dumps(tags, sort_keys=True)}||{source_url}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()

# -----------------------------
# Helpers
# -----------------------------
def run(cmd: List[str], check: bool = True) -> subprocess.CompletedProcess:
    """
    Run an external command and capture its stdout and stderr as text.

    Args:
        cmd: The command and its arguments, as a list of strings.
        check: If ``True``, raise ``CalledProcessError`` on a non-zero exit code.

    Returns:
        The completed process. Its ``stdout`` and ``stderr`` are strings.

    Example:
        >>> result = run(["ffprobe", "-version"], check=False)
        >>> result.returncode  # 0 when ffprobe is installed
        0
    """
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=check)

def ensure_tools_available() -> None:
    """
    Check that ``yt-dlp``, ``ffmpeg`` and ``ffprobe`` can be launched.

    Each tool is run with ``-version``. Its exit code is not checked, only
    whether the executable can be started at all.

    Raises:
        RuntimeError: If a tool cannot be found or started. The message names
            the missing tool.

    Example:
        >>> ensure_tools_available()  # returns silently when all tools exist
    """
    for tool in ("yt-dlp", "ffmpeg", "ffprobe"):
        try:
            run([tool, "-version"], check=False)
        except Exception as e:
            raise RuntimeError(f"Missing required tool '{tool}'. Install it and ensure it's on PATH.") from e

def is_youtube_url(url: str) -> bool:
    """
    Tell whether a URL points to YouTube.

    The check is a case-insensitive substring match for ``youtube.com`` or
    ``youtu.be``. An empty or ``None`` URL returns ``False``.

    Args:
        url: The URL to check.

    Returns:
        ``True`` for YouTube URLs, otherwise ``False``.

    Example:
        >>> is_youtube_url("https://youtu.be/XXXX")
        True
        >>> is_youtube_url("https://vimeo.com/12345")
        False
    """
    u = (url or "").lower()
    return "youtube.com" in u or "youtu.be" in u

# -----------------------------
# YouTube-hardened download
# -----------------------------
def _ytdlp_base_args() -> List[str]:
    """
    Return the yt-dlp options shared by metadata probes and downloads.

    Always includes ``--no-playlist``. Adds ``--cookies`` when
    ``SOAKINGARRI_YTDLP_COOKIES`` is set.

    Returns:
        A list of command-line arguments, starting with ``yt-dlp``.

    Example:
        >>> _ytdlp_base_args()  # with no cookies file set
        ['yt-dlp', '--no-playlist']
        >>> YTDLP_COOKIES = "cookies.txt"; _ytdlp_base_args()  # doctest: +SKIP
        ['yt-dlp', '--no-playlist', '--cookies', 'cookies.txt']
    """
    args = ["yt-dlp", "--no-playlist"]
    if YTDLP_COOKIES:
        args.extend(["--cookies", YTDLP_COOKIES])
    return args

def probe_video_duration(url: str) -> Optional[float]:
    """
    Get a video's length in seconds from yt-dlp metadata, without downloading it.

    Args:
        url: The video URL.

    Returns:
        The length in seconds, or ``None`` if yt-dlp does not report one (for
        example, a live stream).

    Raises:
        subprocess.CalledProcessError: If yt-dlp cannot read the video.

    Example:
        >>> probe_video_duration("https://www.youtube.com/watch?v=jNQXAC9IVRw")  # doctest: +SKIP
        19.0
    """
    r = run(_ytdlp_base_args() + ["--print", "duration", url], check=True)
    lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip()]
    if not lines:
        return None
    try:
        return float(lines[-1])
    except ValueError:
        return None

def download_video(url: str, out_dir: Path,
                   section: Optional[Tuple[float, float]] = None) -> Path:
    """
    Download a video with ``yt-dlp``, hardened for YouTube.

    Options used:
        - ``--no-playlist``: download only the single video, never a playlist.
        - ``-f bv*+ba/b``: best video plus audio, falling back to the best
          single file.
        - ``--remux-video mp4``: use an MP4 container when possible.
        - ``--retries`` and ``--fragment-retries`` set to 10.
        - ``--concurrent-fragments 4``: parallel fragment downloads.
        - With ``section``: ``--download-sections`` fetches only that time range
          and ``--force-keyframes-at-cuts`` makes the cut frame-accurate.
        - Output name ``<id>_<title>.<ext>``, or ``<id>_<start>-<end>_<title>.<ext>``
          for a section, so different sections of one video never collide.

    The path comes from yt-dlp itself (``--print after_move:filepath``), so the
    function returns the file it just wrote, even if yt-dlp skipped the download
    because that file already existed.

    If ``SOAKINGARRI_YTDLP_COOKIES`` is set, its cookies file is passed on too.

    Args:
        url: The video URL to download.
        out_dir: Directory to save into. Created if it does not exist.
        section: Optional ``(start, end)`` in seconds. Only this range is
            downloaded. ``None`` downloads the whole video.

    Returns:
        Path to the downloaded file.

    Raises:
        subprocess.CalledProcessError: If ``yt-dlp`` exits with an error.
        RuntimeError: If yt-dlp does not report an output file.

    Example:
        >>> video = download_video("https://www.youtube.com/watch?v=XXXX", Path("work"),
        ...                        section=(10.0, 60.0))  # doctest: +SKIP
        >>> video.name  # doctest: +SKIP
        'XXXX_10-60_Title.mp4'
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # stable naming prevents collisions and helps dedupe; sections get their own names
    if section:
        s, e = section
        out_template = str(out_dir / f"%(id)s_{s:g}-{e:g}_%(title).80s.%(ext)s")
    else:
        out_template = str(out_dir / "%(id)s_%(title).80s.%(ext)s")

    cmd = _ytdlp_base_args() + [
        "--retries", "10",
        "--fragment-retries", "10",
        "--concurrent-fragments", "4",
        "-o", out_template,
        "-f", "bv*+ba/b",          # best video+audio, else best single file
        "--remux-video", "mp4",     # ensure mp4 container when possible
        "--no-simulate",            # --print would otherwise imply simulate
        "--print", "after_move:filepath",
    ]
    if section:
        s, e = section
        cmd.extend(["--download-sections", f"*{s:g}-{e:g}", "--force-keyframes-at-cuts"])
    cmd.append(url)

    r = run(cmd, check=True)

    lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError("yt-dlp download produced no output file.")
    path = Path(lines[-1])
    if not path.exists():
        raise RuntimeError(f"yt-dlp reported a file that does not exist: {path}")
    return path

def get_video_duration(video_path: Path) -> float:
    """
    Return the length of a video file in seconds, using ``ffprobe``.

    Args:
        video_path: Path to the video file.

    Returns:
        The container duration as a float. Returns ``0.0`` if ffprobe prints
        nothing.

    Raises:
        subprocess.CalledProcessError: If ffprobe fails, for example on a
            file that is not a readable video.

    Example:
        >>> get_video_duration(Path("clip.mp4"))  # e.g. merged length, 42.5  # doctest: +SKIP
        42.5
    """
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path)
    ]
    r = run(cmd, check=True)
    return float((r.stdout or "").strip() or 0.0)

# -----------------------------
# Timestamp generator
# -----------------------------
def generate_timestamps(duration: float, mode: str, count: int = 10, interval: float = 5.0,
                        custom: Optional[List[float]] = None) -> List[float]:
    """
    Produce the time offsets (in seconds) at which to extract frames or clips.

    Modes:
        - ``"random"``: ``count`` uniformly random times in ``[0, duration)``,
          sorted.
        - ``"interval"``: a time every ``interval`` seconds from 0 up to, but
          not including, ``duration``. ``count`` is ignored in this mode.
        - ``"custom"``: the times in ``custom``, sorted. Returns an empty list
          when ``custom`` is not given.

    Args:
        duration: Length of the usable section in seconds. If it is zero or
            negative, an empty list is returned.
        mode: One of ``"random"``, ``"interval"`` or ``"custom"``.
        count: Number of timestamps for ``"random"`` mode.
        interval: Spacing in seconds for ``"interval"`` mode.
        custom: Explicit times in seconds for ``"custom"`` mode.

    Returns:
        A sorted list of float timestamps relative to the start of the section.

    Raises:
        ValueError: If ``mode`` is not one of the supported modes.

    Example:
        >>> generate_timestamps(30.0, "interval", interval=10)
        [0.0, 10.0, 20.0]
        >>> generate_timestamps(30.0, "custom", custom=[25, 5])
        [5, 25]
    """
    if duration <= 0:
        return []
    if mode == "random":
        return sorted(random.uniform(0, duration) for _ in range(count))
    elif mode == "interval":
        return list(np.arange(0, duration, interval))
    elif mode == "custom":
        return sorted(custom or [])
    else:
        raise ValueError(f"Invalid mode: {mode}")

# -----------------------------
# Extraction
# -----------------------------
def lanczos_filter(factor: int) -> str:
    """
    Build the ffmpeg video filter that upscales by an integer factor with Lanczos.

    Args:
        factor: Scale multiplier, for example 2 for double width and height.

    Returns:
        A filter string such as ``"scale=iw*2:ih*2:flags=lanczos"``.

    Raises:
        ValueError: If ``factor`` is less than 1.

    Example:
        >>> lanczos_filter(2)
        'scale=iw*2:ih*2:flags=lanczos'
    """
    if factor < 1:
        raise ValueError(f"Upscale factor must be >= 1, got {factor}")
    return f"scale=iw*{factor}:ih*{factor}:flags=lanczos"

def upscale_esrgan(paths: List[Path], factor: int) -> List[Path]:
    """
    Upscale image files in place with Real-ESRGAN.

    Each file is passed to ``esrgan_upscale.py``, which runs under the
    Real-ESRGAN virtualenv (``ESRGAN_PYTHON``). Because that interpreter has
    torch, this is much slower than Lanczos, and it may use the Apple GPU.

    Args:
        paths: Image files to upscale. They are replaced by the upscaled version.
        factor: Final scale factor, for example 2.

    Returns:
        The same paths, after upscaling.

    Raises:
        RuntimeError: If the helper fails. The message includes its error output.
        FileNotFoundError: If the Real-ESRGAN interpreter or weights are missing.

    Example:
        >>> frames = extract_images(Path("video.mp4"), [1.0], IMAGE_DIR, "sg_demo")  # doctest: +SKIP
        >>> upscale_esrgan(frames, 2)  # replaces each frame with a 2x version  # doctest: +SKIP
    """
    if not paths:
        return paths
    _check_esrgan_ready()

    # Copy into a staging folder under simple names, upscale the folder with one
    # model load, then move each result back over its original path.
    stage_in = paths[0].parent / f"_esrgan_in_{os.getpid()}"
    stage_out = paths[0].parent / f"_esrgan_out_{os.getpid()}"
    try:
        stage_in.mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(paths):
            shutil.copy(p, stage_in / f"{i:05d}{p.suffix}")
        upscale_dir_esrgan(stage_in, stage_out, factor)
        for i, p in enumerate(paths):
            os.replace(stage_out / f"{i:05d}{p.suffix}", p)
    finally:
        shutil.rmtree(stage_in, ignore_errors=True)
        shutil.rmtree(stage_out, ignore_errors=True)
    return paths

def _check_esrgan_ready() -> None:
    """
    Check that the Real-ESRGAN interpreter, weights, and helper script all exist.

    Raises:
        FileNotFoundError: If ``ESRGAN_PYTHON``, ``ESRGAN_WEIGHTS`` or
            ``ESRGAN_HELPER`` is missing. The message says which one.

    Example:
        >>> _check_esrgan_ready()  # doctest: +SKIP
        >>> _check_esrgan_ready()  # with the venv removed  # doctest: +SKIP
        Traceback (most recent call last):
        FileNotFoundError: Real-ESRGAN python not found: ...
    """
    if not Path(ESRGAN_PYTHON).exists():
        raise FileNotFoundError(
            f"Real-ESRGAN python not found: {ESRGAN_PYTHON}. "
            "Set SOAKINGARRI_ESRGAN_PYTHON or create the venv."
        )
    if not ESRGAN_WEIGHTS.exists():
        raise FileNotFoundError(f"Real-ESRGAN weights not found: {ESRGAN_WEIGHTS}")
    if not ESRGAN_HELPER.exists():
        raise FileNotFoundError(f"Real-ESRGAN helper not found: {ESRGAN_HELPER}")

def upscale_dir_esrgan(src_dir: Path, dst_dir: Path, factor: int) -> None:
    """
    Upscale every image in ``src_dir`` into ``dst_dir`` with one Real-ESRGAN run.

    The model loads once for the whole folder, which is what makes clips
    practical. File names are kept.

    Args:
        src_dir: Folder of input frames (PNG or JPEG).
        dst_dir: Folder for the upscaled frames. Created if needed.
        factor: Final scale factor, for example 2.

    Raises:
        RuntimeError: If the helper fails. The message includes its error output.

    Example:
        >>> upscale_dir_esrgan(Path("frames_in"), Path("frames_out"), 2)  # doctest: +SKIP
    """
    _check_esrgan_ready()
    _run_esrgan_helper(str(src_dir), str(dst_dir), "--scale", str(factor))

def _run_esrgan_helper(*args: str) -> None:
    """
    Run ``esrgan_upscale.py`` in the Real-ESRGAN interpreter and raise on failure.

    Args:
        *args: Arguments passed to the helper, such as an input path, an output
            path, and ``--scale 2``. ``--weights`` is added automatically.

    Raises:
        RuntimeError: If the helper exits with a non-zero code. The message ends
            with the helper's error output.

    Example:
        >>> _run_esrgan_helper("frame.jpg", "frame_2x.jpg", "--scale", "2")  # doctest: +SKIP
        >>> _run_esrgan_helper("missing.jpg", "out.jpg")  # doctest: +SKIP
        Traceback (most recent call last):
        RuntimeError: Real-ESRGAN failed: ...
    """
    r = subprocess.run(
        [ESRGAN_PYTHON, str(ESRGAN_HELPER), *args, "--weights", str(ESRGAN_WEIGHTS)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"Real-ESRGAN failed: {r.stderr.strip()[-500:]}")

def clip_frame_rate(video_path: Path) -> str:
    """
    Return the frame rate of a video as an ffmpeg rate string, such as ``"30000/1001"``.

    Args:
        video_path: Path to the video file.

    Returns:
        The rate string from ffprobe's ``r_frame_rate``.

    Example:
        >>> clip_frame_rate(Path("clip.mp4"))  # doctest: +SKIP
        '30/1'
    """
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=r_frame_rate",
             "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)], check=True)
    return (r.stdout or "").strip() or "30/1"


def source_height(video_path: Path) -> int:
    """
    Return the height in pixels of a video's first video stream, using ``ffprobe``.

    Returns ``0`` if ffprobe gives no usable answer, so the source is not treated as HD.

    Example:
        >>> source_height(Path("clip.mp4"))  # doctest: +SKIP
        1080
    """
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=height",
             "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)], check=False)
    try:
        return int((r.stdout or "").strip().splitlines()[0])
    except (ValueError, IndexError):
        return 0


def social_9x16_filter() -> str:
    """
    Return the ffmpeg filter that fits a clip into a 1080x1920 (9:16) frame.

    The whole picture is kept: it is scaled to fit, then centred with black bars
    on the sides (or above and below), so nothing is cropped.

    Example:
        >>> social_9x16_filter()
        'scale=1080:1920:force_original_aspect_ratio=decrease,pad=1080:1920:(ow-iw)/2:(oh-ih)/2:black'
    """
    return (f"scale={SOCIAL_WIDTH}:{SOCIAL_HEIGHT}:force_original_aspect_ratio=decrease,"
            f"pad={SOCIAL_WIDTH}:{SOCIAL_HEIGHT}:(ow-iw)/2:(oh-ih)/2:black")


def clip_video_filter(upscale_vf: Optional[str]) -> Optional[str]:
    """
    Combine an upscale filter (or None) with the 9:16 preset for clips.

    Returns:
        The combined ffmpeg filter string, or None when neither applies.
    """
    parts = [p for p in (upscale_vf, social_9x16_filter() if SOCIAL_9X16_CLIPS else None) if p]
    return ",".join(parts) if parts else None


def extract_clips_esrgan(video_path: Path, timestamps: List[float], clip_length: float,
                         out_dir: Path, prefix: str, factor: int,
                         clip_vf: Optional[str] = None) -> List[Path]:
    """
    Cut clips and upscale them with Real-ESRGAN. The clips are muted.

    For each timestamp this function:
        1. Cuts a native-resolution clip with ``extract_clips``.
        2. Splits it into PNG frames.
        3. Upscales all frames in one Real-ESRGAN run.
        4. Re-encodes the frames to H.264 at the original frame rate, without audio.

    Work folders are removed afterwards. Final clips use the same names as
    ``extract_clips``: ``<prefix>_clip_000.mp4`` and so on.

    Args:
        video_path: Path to the source video.
        timestamps: Start times in seconds for each clip.
        clip_length: Length of each clip in seconds.
        out_dir: Directory for the final MP4 files.
        prefix: Name prefix, usually from ``job_prefix``.
        factor: Final scale factor, for example 2.

    Returns:
        Paths of the upscaled clips that were written. Slower than
        ``extract_clips``, by a large factor: each frame goes through the model.

    Raises:
        subprocess.CalledProcessError: If ffmpeg fails.
        RuntimeError: If the Real-ESRGAN helper fails.

    Example:
        >>> clips = extract_clips_esrgan(Path("video.mp4"), [3.0], 2.0, CLIP_DIR, "sg_demo", 2)  # doctest: +SKIP
        >>> clips[0].name  # doctest: +SKIP
        'sg_demo_clip_000.mp4'
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    work_root = out_dir / f"_work_{prefix}"
    outputs: List[Path] = []
    try:
        for i, t in enumerate(timestamps):
            step = work_root / f"clip_{i:03d}"
            native_list = extract_clips(video_path, [t], clip_length, step / "native", f"{prefix}_n{i:03d}")
            if not native_list:
                continue
            native = native_list[0]

            frames_in = step / "frames_in"
            frames_out = step / "frames_out"
            frames_in.mkdir(parents=True, exist_ok=True)
            run(["ffmpeg", "-hide_banner", "-loglevel", "error",
                 "-i", str(native), str(frames_in / "%05d.png")], check=True)

            upscale_dir_esrgan(frames_in, frames_out, factor)

            output = out_dir / f"{prefix}_clip_{i:03d}.mp4"
            run(["ffmpeg", "-hide_banner", "-loglevel", "error",
                 "-framerate", clip_frame_rate(native),
                 "-i", str(frames_out / "%05d.png"),
                 "-i", str(native),
                 "-map", "0:v",
                 *(["-vf", clip_vf] if clip_vf else []),
                 "-c:v", "libx264", "-pix_fmt", "yuv420p",
                 "-an", "-y", str(output)], check=True)  # clips are muted
            if output.exists():
                outputs.append(output)
    finally:
        shutil.rmtree(work_root, ignore_errors=True)
    return outputs

def extract_images(video_path: Path, timestamps: List[float], out_dir: Path, prefix: str,
                   vf: Optional[str] = None) -> List[Path]:
    """
    Save one JPEG frame from the video at each timestamp, using ``ffmpeg``.

    Files are named ``<prefix>_frame_000.jpg``, ``<prefix>_frame_001.jpg``, and
    so on. The output directory is created if needed. Each frame is saved at
    JPEG quality 2 (high quality), and existing files are overwritten.

    Args:
        video_path: Path to the source video.
        timestamps: Times in seconds at which to capture frames.
        out_dir: Directory for the JPEG files.
        prefix: Name prefix, usually from ``job_prefix``.
        vf: Optional ffmpeg video filter, such as ``lanczos_filter(2)``.
            ``None`` keeps the original resolution.

    Returns:
        Paths of the frames that were written.

    Raises:
        subprocess.CalledProcessError: If ffmpeg fails on any frame.

    Example:
        >>> frames = extract_images(Path("video.mp4"), [1.0, 6.5], IMAGE_DIR, "sg_demo")  # doctest: +SKIP
        >>> [p.name for p in frames]  # doctest: +SKIP
        ['sg_demo_frame_000.jpg', 'sg_demo_frame_001.jpg']
        >>> # Same frames at double resolution
        >>> extract_images(Path("video.mp4"), [1.0], IMAGE_DIR, "sg_big", vf=lanczos_filter(2))  # doctest: +SKIP
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: List[Path] = []
    for i, t in enumerate(timestamps):
        output = out_dir / f"{prefix}_frame_{i:03d}.jpg"
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-ss", str(t), "-i", str(video_path),
            "-frames:v", "1",
            *(["-vf", vf] if vf else []),
            "-q:v", "2", "-y", str(output)
        ]
        run(cmd, check=True)
        if output.exists():
            outputs.append(output)
    return outputs

def extract_clips(video_path: Path, timestamps: List[float], clip_length: float, out_dir: Path, prefix: str,
                  vf: Optional[str] = None) -> List[Path]:
    """
    Cut a short H.264/AAC MP4 clip from the video at each timestamp, using ``ffmpeg``.

    Files are named ``<prefix>_clip_000.mp4``, ``<prefix>_clip_001.mp4``, and
    so on. The output directory is created if needed. Existing files are
    overwritten.

    Args:
        video_path: Path to the source video.
        timestamps: Start times in seconds for each clip.
        clip_length: Length of each clip in seconds.
        out_dir: Directory for the MP4 files.
        prefix: Name prefix, usually from ``job_prefix``.
        vf: Optional ffmpeg video filter, such as ``lanczos_filter(2)``.
            ``None`` keeps the original resolution.

    Returns:
        Paths of the clips that were written.

    Raises:
        subprocess.CalledProcessError: If ffmpeg fails on any clip.

    Example:
        >>> clips = extract_clips(Path("video.mp4"), [3.0], 2.0, CLIP_DIR, "sg_demo")  # doctest: +SKIP
        >>> clips[0].name  # doctest: +SKIP
        'sg_demo_clip_000.mp4'
        >>> extract_clips(Path("video.mp4"), [3.0], 2.0, CLIP_DIR, "sg_big", vf=lanczos_filter(2))  # doctest: +SKIP
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: List[Path] = []
    for i, t in enumerate(timestamps):
        output = out_dir / f"{prefix}_clip_{i:03d}.mp4"
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-ss", str(t), "-i", str(video_path),
            "-t", str(clip_length),
            *(["-vf", vf] if vf else []),
            "-c:v", "libx264", "-an", "-y", str(output)  # clips are muted
        ]
        run(cmd, check=True)
        if output.exists():
            outputs.append(output)
    return outputs

# -----------------------------
# Jobs
# -----------------------------
def read_jobs(jsonl_path: Path) -> List[Dict[str, Any]]:
    """
    Read extraction jobs from a JSON Lines file.

    Each non-blank line must be a single JSON object. Blank lines are skipped.
    Jobs are not validated here; use ``validate_job`` for that.

    Args:
        jsonl_path: Path to the ``.jsonl`` file.

    Returns:
        One dictionary per job, in file order.

    Raises:
        FileNotFoundError: If the file does not exist.
        json.JSONDecodeError: If a line is not valid JSON.

    Example:
        >>> jobs = read_jobs(Path("jobs.jsonl"))  # doctest: +SKIP
        >>> jobs[0]["url"]  # doctest: +SKIP
        'https://www.youtube.com/watch?v=XXXX'
    """
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Jobs file not found: {jsonl_path}")
    jobs: List[Dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            jobs.append(json.loads(line))
    return jobs

def validate_job(job: Dict[str, Any]) -> None:
    """
    Check that a job has what the extractor needs. Raises if it does not.

    Rules:
        - ``url`` must be present and not blank. YouTube and other sites that
          ``yt-dlp`` supports are both accepted.
        - ``tags.polarity`` must be the string ``"positive"`` or ``"negative"``
          (case-insensitive). This is the Reality polarity, the opposite of
          Expectation.

    Args:
        job: One job dictionary, as returned by ``read_jobs``.

    Raises:
        ValueError: If ``url`` is missing or ``polarity`` is not valid.

    Example:
        >>> validate_job({"url": "https://youtu.be/XXXX", "tags": {"polarity": "Positive"}})
        >>> validate_job({"url": "https://youtu.be/XXXX", "tags": {}})
        Traceback (most recent call last):
            ...
        ValueError: Job.tags.polarity must be a STRING: 'positive' or 'negative'. ...
    """
    url = (job.get("url") or "").strip()
    if not url:
        raise ValueError("Job is missing 'url' (paste the link into the job file).")

    # YouTube is supported explicitly; other URLs may also work if yt-dlp supports them
    if is_youtube_url(url):
        pass  # allowed

    tags = job.get("tags", {}) or {}
    pol = str(tags.get("polarity", "")).strip().lower()  # Option 1: string
    if pol not in ("positive", "negative"):
        raise ValueError(
            "Job.tags.polarity must be a STRING: 'positive' or 'negative'. "
            "This polarity represents Reality polarity (opposite of Expectation)."
        )

    upscale = str(job.get("upscale", "none")).strip().lower()
    if upscale not in ("none", "", "lanczos", "esrgan"):
        raise ValueError(f"Unknown upscale '{upscale}'. Use 'none', 'lanczos' or 'esrgan'.")

def job_prefix(job: Dict[str, Any]) -> str:
    """
    Build the filename prefix for a job's extracted files.

    The prefix is ``sg_`` followed by the first 10 hex characters of the SHA-1
    hash of the job URL. The same URL always gives the same prefix.

    Args:
        job: A job dictionary with a ``url`` key.

    Returns:
        A prefix such as ``"sg_3fa85f64a1"``.

    Example:
        >>> job_prefix({"url": "https://youtu.be/XXXX"})  # value depends on the URL
        'sg_...'
    """
    url = (job.get("url") or "").strip()
    # Include the range, so two jobs on the same video with different times never share file names.
    key = f"{url}|{job.get('start', 0)}|{job.get('end', '')}"
    h = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
    return f"sg_{h}"

def add_assets_to_catalog(catalog: Dict[str, Any], paths: List[Path], kind: str,
                          tags: Dict[str, Any], source_url: str,
                          extra_meta: Optional[Dict[str, Any]] = None) -> int:
    """
    Add extracted files to the catalog's ``assets`` list.

    Files that do not exist, and files whose resolved path is already in the
    catalog, are skipped. Each new entry records the asset ID, kind, path,
    normalized tags, source URL, and creation time. Any ``extra_meta`` keys are
    merged into the entry. The catalog is modified in place.

    Args:
        catalog: The catalog dictionary, from ``load_catalog``.
        paths: Files to register.
        kind: ``"image"`` or ``"video"``.
        tags: Raw job tags. They are normalized with ``normalize_tags``.
        source_url: URL of the source video.
        extra_meta: Optional extra fields, such as job range and duration.

    Returns:
        The number of assets added.

    Example:
        >>> catalog = load_catalog()
        >>> n = add_assets_to_catalog(catalog, [Path("frame.jpg")], "image",
        ...                           {"polarity": "positive"}, "https://youtu.be/XXXX")
        >>> n  # 1 if frame.jpg exists and is not yet in the catalog  # doctest: +SKIP
        1
    """
    extra_meta = extra_meta or {}
    existing_paths = {a.get("path") for a in catalog.get("assets", [])}

    added = 0
    for p in paths:
        if not p.exists():
            continue
        sp = str(p.resolve())
        if sp in existing_paths:
            continue

        asset_tags = normalize_tags(tags)  # normalize into lists (catalog format)
        asset_id = make_asset_id(sp, asset_tags, source_url=source_url)

        catalog.setdefault("assets", []).append({
            "asset_id": asset_id,
            "kind": kind,               # "image" or "video"
            "path": sp,
            "tags": asset_tags,         # includes polarity (Reality polarity)
            "source_url": source_url,
            "created_at": int(time.time()),
            **extra_meta
        })
        added += 1
    return added

# -----------------------------
# S3 upload
# -----------------------------
def upload_outputs_to_s3(paths: List[Path], kind: str) -> Dict[str, str]:
    """
    Upload extracted images or clips to the S3 bucket in ``S3_BUCKET``.

    Images go under ``S3_PREFIXES["images"]`` (default ``images/``) and clips
    under ``S3_PREFIXES["clips"]`` (default ``clips/``). For example, a frame
    becomes ``s3://meme.images/images/sg_14fc847748_frame_000.jpg``. The content
    type is set from the file extension. Re-running a job overwrites objects
    with the same key.

    Does nothing when ``SOAKINGARRI_S3_BUCKET`` is not set. Missing local files
    are skipped. The full downloaded source video is not uploaded.

    AWS credentials come from the standard boto3 chain (``~/.aws/credentials``,
    environment variables, or an IAM role).

    Args:
        paths: Local files to upload.
        kind: ``"images"`` or ``"clips"``. Chooses the S3 folder.

    Returns:
        A dictionary from each uploaded file's resolved local path to its
        ``s3://bucket/key`` URI. Empty when uploads are disabled.

    Raises:
        ValueError: If ``kind`` is not ``"images"`` or ``"clips"``.
        RuntimeError: If boto3 is not installed.
        botocore.exceptions.ClientError: If S3 rejects an upload (bad bucket,
            missing permission, and so on).

    Example:
        >>> uris = upload_outputs_to_s3([Path("frame.jpg")], "images")  # doctest: +SKIP
        >>> uris  # doctest: +SKIP
        {'/abs/path/frame.jpg': 's3://meme.images/images/frame.jpg'}
    """
    if kind not in S3_PREFIXES:
        raise ValueError(f"kind must be 'images' or 'clips', got {kind!r}")
    if not S3_BUCKET or not paths:
        return {}
    try:
        import boto3
    except ImportError as e:
        raise RuntimeError("S3 upload needs boto3: pip install boto3") from e

    s3 = boto3.client("s3", region_name=S3_REGION)
    uris: Dict[str, str] = {}
    for p in paths:
        if not p.exists():
            continue
        key = f"{S3_PREFIXES[kind]}{p.name}"
        content_type = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        s3.upload_file(str(p), S3_BUCKET, key, ExtraArgs={"ContentType": content_type})
        uris[str(p.resolve())] = f"s3://{S3_BUCKET}/{key}"
    return uris

# -----------------------------
# Runner
# -----------------------------
def remove_job_temp(folder: Path) -> None:
    """
    Delete the files in a per-job download folder, then the folder itself.

    Only files directly inside ``folder`` are removed. Partial downloads
    (``.part``) count too. The folder is removed only if it is empty afterwards.

    Args:
        folder: The per-job folder under ``TEMP_VIDEO_DIR``.

    Example:
        >>> remove_job_temp(TEMP_VIDEO_DIR / "sg_3fa85f64a1")  # doctest: +SKIP
    """
    if not folder.exists():
        return
    for f in folder.iterdir():
        if f.is_file():
            f.unlink(missing_ok=True)
    try:
        folder.rmdir()
    except OSError:
        pass  # something else is still in there; leave it alone

def run_extractor_jobs(jobs_path: Path) -> Dict[str, Any]:
    """
    Run every job in a JSONL file and update the media catalog.

    For each job, in order, this function:
        1. Validates the job. Failures are logged and the job is skipped.
        2. Downloads the video (or just the wanted section) into a temporary
           per-job folder, which is deleted when the job ends.
        3. Works out the usable range from ``start`` and ``end``, which are
           clamped to the video duration.
        4. Extracts frames (``frames``, default true) and clips (``clips``,
           default true) using the job's settings.
        5. Registers the new files in the catalog.

    Failed jobs do not stop the run. The catalog is saved once, at the end.

    Args:
        jobs_path: Path to the ``.jsonl`` jobs file.

    Returns:
        A summary dictionary with ``jobs_total``, ``jobs_ok``, ``jobs_failed``,
        ``assets_added``, ``media_catalog_path`` and ``imageidea_dir``.

    Raises:
        RuntimeError: If ``yt-dlp``, ``ffmpeg`` or ``ffprobe`` is missing.
        FileNotFoundError: If the jobs file does not exist.

    Example:
        >>> report = run_extractor_jobs(Path("jobs.jsonl"))  # doctest: +SKIP
        >>> report["jobs_ok"], report["jobs_failed"]  # doctest: +SKIP
        (3, 0)
    """
    ensure_tools_available()

    catalog = load_catalog()
    jobs = read_jobs(jobs_path)

    total_jobs = len(jobs)
    jobs_ok = 0
    jobs_failed = 0
    total_added_assets = 0

    for idx, job in enumerate(jobs, start=1):
        work_dir = None  # per-job download folder under TEMP_VIDEO_DIR, created below
        try:
            validate_job(job)
            url = (job["url"] or "").strip()

            # Tags: keep as-is (Option 1 polarity string); catalog normalization happens later
            tags = job.get("tags", {}) or {}

            # Range window. The length comes from metadata, so only the wanted part is downloaded.
            start = float(job.get("start", 0) or 0)
            end_raw = job.get("end", None)
            duration = probe_video_duration(url)  # None if yt-dlp cannot tell
            end = float(end_raw) if end_raw not in (None, "", "None") else duration

            # Per-job folder for the source download, e.g. data/temp_full_video/sg_3fa85f64a1/.
            # It is emptied and removed in the `finally` below.
            work_dir = TEMP_VIDEO_DIR / job_prefix(job)
            work_dir.mkdir(parents=True, exist_ok=True)

            if end is None:
                # Length unknown and no end given: fall back to downloading everything.
                video_path = download_video(url, work_dir)
                section = None
                end = get_video_duration(video_path)
                duration = end
            else:
                if duration is not None:
                    end = min(end, duration)
                if end <= start:
                    raise ValueError(f"Invalid start/end. start={start}, end={end}, duration={duration}")
                video_path = download_video(url, work_dir, section=(start, end))
                section = (start, end)

            if end <= start:
                raise ValueError(f"Invalid start/end. start={start}, end={end}, duration={duration}")

            usable_duration = end - start
            # A section download starts at `start`, so timestamps are relative to the file.
            # A full download keeps the original timeline, so offset by `start`.
            offset = 0.0 if section else start

            # Settings
            frames = bool(job.get("frames", True))
            frame_mode = str(job.get("frame_mode", "interval"))
            frame_interval = float(job.get("frame_interval", 5))
            frame_count = int(job.get("frame_count", 10))
            frame_custom = job.get("frame_custom_times", None)

            clips = bool(job.get("clips", True))
            clip_mode = str(job.get("clip_mode", "random"))
            clip_count = int(job.get("clip_count", 8))
            clip_length = float(job.get("clip_length", 2))

            # Upscaling: "none" (default), "lanczos" (frames + clips), or "esrgan" (frames only)
            upscale = str(job.get("upscale", "none")).strip().lower()
            upscale_factor = int(job.get("upscale_factor", 2))
            if upscale == "esrgan" and SKIP_ESRGAN_IF_HD and source_height(video_path) >= HD_MIN_HEIGHT:
                upscale = "none"  # already HD: keep the source resolution, no ESRGAN
            vf = lanczos_filter(upscale_factor) if upscale == "lanczos" else None
            clip_vf = clip_video_filter(vf)

            prefix = job_prefix(job)

            extracted_images: List[Path] = []
            if frames:
                image_times = generate_timestamps(
                    usable_duration,
                    frame_mode,
                    count=frame_count,
                    interval=frame_interval,
                    custom=frame_custom
                )
                image_times = [t + offset for t in image_times]
                extracted_images = extract_images(video_path, image_times, IMAGE_DIR, prefix, vf=vf)
                if upscale == "esrgan":
                    upscale_esrgan(extracted_images, upscale_factor)

            extracted_clips: List[Path] = []
            if clips:
                clip_times = generate_timestamps(
                    usable_duration,
                    clip_mode,
                    count=clip_count,
                    interval=frame_interval,
                    custom=job.get("clip_custom_times", None)  # used when clip_mode is "custom"
                )
                clip_times = [t + offset for t in clip_times]
                if upscale == "esrgan":
                    extracted_clips = extract_clips_esrgan(video_path, clip_times, clip_length,
                                                           CLIP_DIR, prefix, upscale_factor,
                                                           clip_vf=clip_vf)
                else:
                    extracted_clips = extract_clips(video_path, clip_times, clip_length, CLIP_DIR, prefix, vf=clip_vf)

            meta = {
                "job_index": idx,
                "job_source": str(jobs_path.name),
                "range_start": start,
                "range_end": end,
                "duration": duration
            }

            # Upload before cataloguing, so a failed upload fails the job and adds nothing for it.
            s3_uris = {
                **upload_outputs_to_s3(extracted_images, "images"),
                **upload_outputs_to_s3(extracted_clips, "clips"),
            }

            added_imgs = add_assets_to_catalog(catalog, extracted_images, "image", tags, url, extra_meta=meta)
            added_vids = add_assets_to_catalog(catalog, extracted_clips, "video", tags, url, extra_meta=meta)
            for asset in catalog.get("assets", []):
                uri = s3_uris.get(asset.get("path"))
                if uri:
                    asset["s3_uri"] = uri

            if S3_BUCKET:
                # The local folders are temporary: delete only the files this job made.
                for temp_file in [*extracted_images, *extracted_clips]:
                    Path(temp_file).unlink(missing_ok=True)

            total_added_assets += (added_imgs + added_vids)
            jobs_ok += 1
            print(f"[OK {idx}/{total_jobs}] added images={added_imgs}, clips={added_vids} url={url}")

        except Exception as e:
            jobs_failed += 1
            print(f"[FAIL {idx}/{total_jobs}] {e}")
        finally:
            if work_dir is not None:
                remove_job_temp(work_dir)  # always remove the downloaded source for this job

    save_catalog(catalog)

    return {
        "jobs_total": total_jobs,
        "jobs_ok": jobs_ok,
        "jobs_failed": jobs_failed,
        "assets_added": total_added_assets,
        "media_catalog_path": str(MEDIA_CATALOG_PATH.resolve()),
        "imageidea_dir": str(IMAGEIDEA_DIR.resolve())
    }

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python image_video_extractor.py <jobs.jsonl>")

    jobs_path = Path(sys.argv[1]).resolve()
    report = run_extractor_jobs(jobs_path)
    print(json.dumps(report, ensure_ascii=False, indent=2))
