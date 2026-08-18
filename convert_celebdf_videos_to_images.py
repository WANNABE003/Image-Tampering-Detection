"""
Convert Celeb-DF videos into image frames for model training.

Input folders:
    CelebDF/Celeb-real          -> authentic images
    CelebDF/Celeb-synthesis     -> tampered images

Output folders:
    ImageTamperingProject/datasets/celebdf/authentic
    ImageTamperingProject/datasets/celebdf/tampered

Default behaviour saves 1 frame every 30 frames. This avoids producing too many
near-duplicate images from each video.

Run:
    python convert_celebdf_videos_to_images.py

Optional examples:
    python convert_celebdf_videos_to_images.py --frame-interval 15
    python convert_celebdf_videos_to_images.py --max-frames-per-video 10
    python convert_celebdf_videos_to_images.py --limit-videos 100
"""

from __future__ import annotations

import argparse
import site
import sys
from pathlib import Path


try:
    user_sites = {
        site.getusersitepackages(),
        str(Path.home() / "AppData" / "Roaming" / "python" / "python312" / "site-packages"),
    }
    for user_site in user_sites:
        if user_site not in sys.path:
            sys.path.append(user_site)
    import cv2
except ImportError as exc:
    raise SystemExit(
        "OpenCV is required to extract frames.\n"
        "Install it first with: pip install opencv-python\n"
        "Then run this script again."
    ) from exc


PROJECT_ROOT = Path(__file__).resolve().parent
CELEBDF_ROOT = PROJECT_ROOT / "CelebDF"
OUTPUT_ROOT = PROJECT_ROOT / "ImageTamperingProject" / "datasets" / "celebdf"

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def list_videos(folder: Path) -> list[Path]:
    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )


def extract_frames(
    video_path: Path,
    output_dir: Path,
    frame_interval: int,
    max_frames_per_video: int | None,
    jpeg_quality: int,
) -> int:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        print(f"[WARN] Could not open video: {video_path}")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)

    frame_index = 0
    saved_count = 0
    video_stem = video_path.stem

    while True:
        success, frame = capture.read()
        if not success:
            break

        if frame_index % frame_interval == 0:
            output_path = output_dir / f"{video_stem}_frame_{saved_count:05d}.jpg"
            cv2.imwrite(
                str(output_path),
                frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality],
            )
            saved_count += 1

            if max_frames_per_video is not None and saved_count >= max_frames_per_video:
                break

        frame_index += 1

    capture.release()
    return saved_count


def convert_split(
    input_dir: Path,
    output_dir: Path,
    label_name: str,
    frame_interval: int,
    max_frames_per_video: int | None,
    limit_videos: int | None,
    jpeg_quality: int,
) -> int:
    videos = list_videos(input_dir)
    if limit_videos is not None:
        videos = videos[:limit_videos]

    print(f"[INFO] {label_name}: found {len(videos)} videos")

    total_saved = 0
    for video_number, video_path in enumerate(videos, start=1):
        saved = extract_frames(
            video_path=video_path,
            output_dir=output_dir,
            frame_interval=frame_interval,
            max_frames_per_video=max_frames_per_video,
            jpeg_quality=jpeg_quality,
        )
        total_saved += saved

        if video_number % 50 == 0 or video_number == len(videos):
            print(
                f"[INFO] {label_name}: processed {video_number}/{len(videos)} videos, "
                f"saved {total_saved} frames"
            )

    return total_saved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract image frames from Celeb-DF videos for training."
    )
    parser.add_argument(
        "--frame-interval",
        type=int,
        default=30,
        help="Save one frame every N frames. Default: 30.",
    )
    parser.add_argument(
        "--max-frames-per-video",
        type=int,
        default=10,
        help="Maximum saved frames per video. Default: 10.",
    )
    parser.add_argument(
        "--limit-videos",
        type=int,
        default=None,
        help="Limit number of videos per class for a quick test.",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        help="JPEG quality for saved frames. Default: 95.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.frame_interval <= 0:
        raise SystemExit("--frame-interval must be greater than 0")
    if args.max_frames_per_video is not None and args.max_frames_per_video <= 0:
        raise SystemExit("--max-frames-per-video must be greater than 0")

    real_dir = CELEBDF_ROOT / "Celeb-real"
    tampered_dir = CELEBDF_ROOT / "Celeb-synthesis"

    if not real_dir.exists():
        raise SystemExit(f"Missing folder: {real_dir}")
    if not tampered_dir.exists():
        raise SystemExit(f"Missing folder: {tampered_dir}")

    authentic_output = OUTPUT_ROOT / "authentic"
    tampered_output = OUTPUT_ROOT / "tampered"

    authentic_count = convert_split(
        input_dir=real_dir,
        output_dir=authentic_output,
        label_name="authentic",
        frame_interval=args.frame_interval,
        max_frames_per_video=args.max_frames_per_video,
        limit_videos=args.limit_videos,
        jpeg_quality=args.jpeg_quality,
    )
    tampered_count = convert_split(
        input_dir=tampered_dir,
        output_dir=tampered_output,
        label_name="tampered",
        frame_interval=args.frame_interval,
        max_frames_per_video=args.max_frames_per_video,
        limit_videos=args.limit_videos,
        jpeg_quality=args.jpeg_quality,
    )

    print("[DONE] Celeb-DF frame extraction completed")
    print(f"[DONE] Authentic frames: {authentic_count}")
    print(f"[DONE] Tampered frames: {tampered_count}")
    print(f"[DONE] Output folder: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
