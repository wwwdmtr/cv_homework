"""Детекция по методике Module_6 и повторное чтение рамок без запуска YOLO."""

import csv
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from Module_6 import scale_fruit

ROOT = Path(__file__).resolve().parent
MODEL = "yolo11s.pt"
VIDEOS = ("no_packet", "packet")


def detector():
    cache = ROOT / ".cache"
    cache.mkdir(exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cache))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("MPLCONFIGDIR", str(cache / "matplotlib"))
    import torch

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    return scale_fruit.load_detector(MODEL)


def open_video(path):
    if not path.is_file():
        raise ValueError(f"Нет файла {path}. Сначала запустите prepare_videos.py.")
    stream = cv2.VideoCapture(str(path))
    if not stream.isOpened() or stream.get(cv2.CAP_PROP_FPS) <= 0:
        stream.release()
        raise ValueError(f"Не удалось открыть {path}.")
    return stream


def predict(video, model, directory):
    """Сохранить порядок рамок, чтобы при равных частотах получить столбики как в скрипте курса."""
    directory.mkdir(parents=True, exist_ok=True)
    stream = open_video(video)
    expected = int(stream.get(cv2.CAP_PROP_FRAME_COUNT))
    index = 0
    try:
        with TemporaryDirectory(dir=directory) as tmp:
            path = Path(tmp) / "boxes.csv"
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file, lineterminator="\n")
                writer.writerow(("frame", "class_id", "class", "x1", "y1", "x2", "y2", "confidence"))
                while True:
                    ok, frame = stream.read()
                    if not ok:
                        break
                    result = model.predict(frame, conf=scale_fruit.CONF, verbose=False, device="cpu")[0]
                    found = scale_fruit.detections(result)
                    for (rect, label, name), score in zip(found, result.boxes.conf.cpu().tolist()):
                        writer.writerow((index, label, name, *map(int, rect), f"{score:.8f}"))
                    if not found:
                        writer.writerow((index, "", "", "", "", "", "", ""))
                    index += 1
                    if index % 100 == 0 or index == expected:
                        print(f"{video.name}  {index}/{expected}", flush=True)
            if not index or (expected and index != expected):
                raise ValueError(f"{video.name} прочитано {index} из {expected} кадров.")
            path.replace(directory / "boxes.csv")
    finally:
        stream.release()


def read_boxes(path):
    frames, scores = [], []
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            index = int(row["frame"])
            if index == len(frames):
                frames.append([])
                scores.append([])
            if index != len(frames) - 1:
                raise ValueError(f"Нарушена нумерация кадров в {path}.")
            if row["class"]:
                rect = tuple(int(row[key]) for key in ("x1", "y1", "x2", "y2"))
                frames[-1].append((rect, int(row["class_id"]), row["class"]))
                scores[-1].append(float(row["confidence"]))
    return frames, scores


def draw_boxes(frame, found):
    view = frame.copy()
    for (x1, y1, x2, y2), class_id, _ in found:
        cv2.rectangle(view, (x1, y1), (x2, y2), scale_fruit.class_color(class_id), 2)
    return view


def annotated(frame, found):
    """Те же три столбика, с крупными подписями для горизонтального кадра."""
    view = draw_boxes(frame, found)
    height, width = frame.shape[:2]
    base = height - 46
    slot = min(192, width // 3)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for rank, (name, value) in enumerate(scale_fruit.top_classes(found)):
        mid = rank * slot + slot // 2
        half = slot // 4
        top = base - max(4, round(height * 0.34 * value))
        color = scale_fruit.BAR_COLORS[rank]
        cv2.rectangle(view, (mid - half, top), (mid + half, base), color, -1)
        for text, y in ((f"{round(100 * value)}%", top - 9), (name, base + 31)):
            size = min(0.9, (slot - 10) / cv2.getTextSize(text, font, 1, 2)[0][0])
            x = mid - cv2.getTextSize(text, font, size, 2)[0][0] // 2
            for thickness, shade in [(6, (15, 15, 15)), (2, (255, 255, 255))]:
                cv2.putText(view, text, (x, y), font, size, shade, thickness, cv2.LINE_AA)
    return view


@contextmanager
def video_writer(path, width, height, fps):
    """Записать размеченное видео H.264 без звука, не оставляя неполный MP4."""
    with TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp) / path.name
        command = [
            "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "-",
            "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast",
            "-crf", "18", "-movflags", "+faststart", str(target),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
            yield proc.stdin
        if proc.returncode:
            raise OSError(f"FFmpeg не смог записать {path}.")
        target.replace(path)
