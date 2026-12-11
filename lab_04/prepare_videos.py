"""Преобразование двух записей коридора в AVI без звука."""

import argparse
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


LAB_DIR = Path(__file__).resolve().parent
FORMATS = {".mov", ".mp4", ".m4v", ".avi", ".mkv"}


def find_video(name):
    matches = [
        path for path in LAB_DIR.iterdir()
        if path.is_file() and path.stem.lower() == name and path.suffix.lower() in FORMATS
    ]
    if len(matches) != 1:
        raise ValueError(f"Положите в lab_04 один файл {name}.MOV или задайте --{name} с путём к ролику.")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--still", type=Path, help="Запись с неподвижной камерой")
    parser.add_argument("--move", type=Path, help="Запись в движении")
    parser.add_argument("--output", type=Path, default=LAB_DIR / "videos")
    args = parser.parse_args()
    if shutil.which("ffmpeg") is None:
        parser.error("Для преобразования видео нужен ffmpeg.")

    try:
        still = (args.still or find_video("still")).resolve(strict=True)
        move = (args.move or find_video("move")).resolve(strict=True)
        if still.samefile(move):
            raise ValueError("Укажите два разных ролика.")
        videos = {"still.avi": still, "move.avi": move}
        if any((args.output / name).resolve() in videos.values() for name in videos):
            raise ValueError("Имена готовых AVI совпадают с исходниками. Укажите другой --output.")

        args.output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output) as temporary:
            staged = Path(temporary)
            for name, source in videos.items():
                subprocess.run([
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
                    "-i", str(source), "-map", "0:v:0", "-an", "-vf", "fps=30",
                    "-c:v", "mpeg4", "-q:v", "3", str(staged / name),
                ], check=True)
            for name in videos:
                (staged / name).replace(args.output / name)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Готовы {args.output / 'still.avi'} и {args.output / 'move.avi'}")


if __name__ == "__main__":
    main()
