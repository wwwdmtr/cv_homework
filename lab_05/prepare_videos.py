"""Подготовить обе записи с мандаринами к покадровому анализу."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

LAB_DIR = Path(__file__).resolve().parent
NAMES = ("no_packet", "packet")


def properties(path):
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,duration,nb_frames,color_transfer", "-of", "json", str(path),
    ], check=True, capture_output=True, text=True)
    streams = json.loads(probe.stdout)["streams"]
    if not streams:
        raise ValueError(f"Нет видеодорожки в {path}.")
    return streams[0]


def convert(source, dest):
    meta = properties(source)
    scale = "scale=1280:1280:force_original_aspect_ratio=decrease:force_divisible_by=2"
    # На телефоне обе записи сделаны в HDR HLG. Сохраняем детали ярких участков плёнки.
    if meta.get("color_transfer") in {"arib-std-b67", "smpte2084"}:
        scale += ":out_color_matrix=bt709:out_primaries=bt709:out_transfer=bt709:intent=perceptual"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(source),
        "-map", "0:v:0", "-map_metadata", "-1", "-an", "-sn", "-dn",
        "-vf", f"fps=30,{scale},setsar=1,format=yuv420p",
        "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-movflags", "+faststart",
        str(dest),
    ], check=True)
    prepared = properties(dest)
    if "duration" in meta and abs(float(prepared["duration"]) - float(meta["duration"])) > 1 / 30:
        raise ValueError(f"Неполная запись {dest.name}.")
    print(f"{source.name} → {dest.name}  {prepared['width']} × {prepared['height']}, "
          f"{prepared['nb_frames']} кадров, {float(prepared['duration']):.2f} с", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-packet", type=Path, default=LAB_DIR / "mandarin_no_packet.MOV")
    parser.add_argument("--packet", type=Path, default=LAB_DIR / "mandarin_packet.MOV")
    parser.add_argument("--output", type=Path, default=LAB_DIR / "videos")
    args = parser.parse_args()
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        parser.error("Нужны ffmpeg и ffprobe. Для HDR используйте FFmpeg 9 с libx264.")
    try:
        paths = [path.resolve(strict=True) for path in (args.no_packet, args.packet)]
        if paths[0].samefile(paths[1]):
            raise ValueError("Укажите две разные записи.")
        if any((args.output / f"{name}.mp4").resolve() in paths for name in NAMES):
            raise ValueError("Каталог вывода должен отличаться от расположения исходных MP4.")
        args.output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output) as tmp:
            for name, source in zip(NAMES, paths):
                convert(source, Path(tmp) / f"{name}.mp4")
            for name in NAMES:
                (Path(tmp) / f"{name}.mp4").replace(args.output / f"{name}.mp4")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
