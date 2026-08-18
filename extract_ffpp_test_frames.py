import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / ".codex-video-deps"))

import cv2


SOURCE_ROOT = Path(r"C:\MMU\Year3_Sem1\FYP\Testing\FaceForensics++_C23")
OUTPUT_ROOT = Path(r"C:\MMU\Year3_Sem1\FYP\Testing\FFPP_Webapp_Test_Frames")
VIDEO_IDS = ("006", "007", "008", "009", "010")
TAMPER_METHODS = ("Deepfakes", "Face2Face", "FaceShifter", "FaceSwap", "NeuralTextures")


def read_frame_at_ratio(video_path, ratio):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        capture.release()
        raise RuntimeError(f"Video has no readable frames: {video_path}")

    frame_index = min(frame_count - 1, max(0, int(frame_count * ratio)))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    success, frame = capture.read()
    capture.release()
    if not success or frame is None:
        raise RuntimeError(f"Could not read frame {frame_index}: {video_path}")
    return frame_index, frame


def select_representative_ratio(video_path):
    candidates = []
    for ratio in (0.40, 0.50, 0.60):
        frame_index, frame = read_frame_at_ratio(video_path, ratio)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = float(gray.mean())
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if 15.0 <= brightness <= 245.0:
            candidates.append((sharpness, ratio, frame_index, frame))

    if not candidates:
        raise RuntimeError(f"No representative frame could be read: {video_path}")

    _, ratio, frame_index, frame = max(candidates, key=lambda item: item[0])
    return ratio, frame_index, frame


def find_single_video(folder, pattern):
    matches = sorted(folder.glob(pattern))
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one video matching {folder / pattern}, found {len(matches)}"
        )
    return matches[0]


def export_frame(video_id, label, method, video_path, destination, ratio):
    frame_index, frame = read_frame_at_ratio(video_path, ratio)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise RuntimeError(f"Could not save frame: {destination}")

    return {
        "Video ID": video_id,
        "Ground Truth": label,
        "Method": method,
        "Source Video": str(video_path),
        "Selected Frame Index": frame_index,
        "Relative Timestamp": ratio,
        "Exported Image": str(destination),
    }


def main():
    rows = []
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    for video_id in VIDEO_IDS:
        authentic_video = find_single_video(SOURCE_ROOT / "original", f"{video_id}.mp4")
        selected_ratio, _, _ = select_representative_ratio(authentic_video)
        rows.append(
            export_frame(
                video_id,
                "Authentic",
                "Original",
                authentic_video,
                OUTPUT_ROOT / video_id / "Authentic" / f"{video_id}.jpg",
                selected_ratio,
            )
        )

        for method in TAMPER_METHODS:
            tampered_video = find_single_video(SOURCE_ROOT / method, f"{video_id}_*.mp4")
            rows.append(
                export_frame(
                    video_id,
                    "Tampered",
                    method,
                    tampered_video,
                    OUTPUT_ROOT
                    / video_id
                    / "Tampered"
                    / f"{method}_{tampered_video.stem}.jpg",
                    selected_ratio,
                )
            )

    manifest_path = OUTPUT_ROOT / "test_frame_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"Exported {len(rows)} images to: {OUTPUT_ROOT}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
