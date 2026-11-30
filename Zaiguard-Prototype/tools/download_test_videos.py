"""
tools/download_test_videos.py

Generates synthetic ffmpeg test-pattern videos for any of entrance.mp4,
server_room.mp4, parking.mp4 missing from recordings/ (the names mediamtx.yml
loops). Test patterns contain no people or vehicles — use real footage to
exercise the classifiers.

Usage:
    uv run tools/download_test_videos.py

"""

import subprocess
import sys
from pathlib import Path

RECORDINGS_DIR = Path("recordings")

def generate_synthetic(name: str, width: int, height: int, duration: int = 60) -> bool:
    """Generate a synthetic test video using ffmpeg (no download needed)."""
    output = RECORDINGS_DIR / name
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi",
        "-i", f"testsrc2=size={width}x{height}:rate=25",
        "-t", str(duration),
        "-c:v", "libx264",
        "-preset", "fast",
        "-pix_fmt", "yuv420p",
        str(output),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=120)
        if result.returncode == 0:
            print(f"  [OK] Generated {name} ({width}x{height}, {duration}s)")
            return True
        else:
            print(f"  [FAIL] ffmpeg failed for {name}: {result.stderr.decode()[:200]}")
            return False
    except FileNotFoundError:
        print("  [FAIL] ffmpeg not found — install it or download videos manually")
        return False
    except subprocess.TimeoutExpired:
        print(f"  [FAIL] ffmpeg timed out for {name}")
        return False


def main():
    RECORDINGS_DIR.mkdir(exist_ok=True)

    existing = [f.name for f in RECORDINGS_DIR.glob("*.mp4")]
    needed = ["entrance.mp4", "server_room.mp4", "parking.mp4"]
    missing = [n for n in needed if n not in existing]

    if not missing:
        print("All test videos already exist in recordings/:")
        for n in needed:
            print(f"  [OK] {n}")
        return

    print(f"Missing {len(missing)} test video(s). Generating synthetic test patterns...")
    print("(These use ffmpeg's built-in test source — no download required)\n")

    specs = {
        "entrance.mp4":    (1920, 1080, 60),
        "server_room.mp4": (1920, 1080, 60),
        "parking.mp4":     (1280, 720,  60),
    }

    success = 0
    for name in missing:
        w, h, dur = specs[name]
        if generate_synthetic(name, w, h, dur):
            success += 1

    print(f"\nGenerated {success}/{len(missing)} videos in recordings/")

    if success < len(missing):
        print("\nAlternative: manually place any .mp4 files in recordings/")
        print("and rename them to match mediamtx.yml expectations:")
        for n in missing:
            print(f"  recordings/{n}")
        print("\nOr download sample footage from:")
        print("  https://www.pexels.com/search/videos/surveillance/")
        print("  https://www.pexels.com/search/videos/security%20camera/")
        print("  https://pixabay.com/videos/search/cctv/")


if __name__ == "__main__":
    main()
