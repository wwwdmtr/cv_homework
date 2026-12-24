"""ЛР №5. Сравнение детекций мандаринов без пакета и в пакете."""

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path
from statistics import mean, median

import cv2
import numpy as np

from Module_6 import scale_fruit
from vision import (
    MODEL, ROOT, VIDEOS, annotated, detector, draw_boxes, open_video, predict, read_boxes, video_writer,
)

CHECK = 0.25


def save_image(path, image):
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 96]):
        raise OSError(f"Не удалось сохранить {path}.")


def frame_stat(index, fps, boxes, scores):
    ranks = scale_fruit.top_classes(boxes)
    row = {"frame": index, "time_s": round(index / fps, 6), "boxes": len(boxes)}
    for j in range(3):
        name, ratio = ranks[j] if j < len(ranks) else ("", 0)
        row[f"class_{j+1}"] = name
        row[f"pct_{j+1}"] = round(ratio * 100, 6)
    orange = sum(name == "orange" for _, _, name in boxes)
    row["orange"] = orange
    row["orange_pct"] = round(100 * orange / max(1, len(boxes)), 6)
    row["boxes_ge025"] = sum(s >= CHECK for s in scores)
    row["orange_ge025"] = sum(s >= CHECK and box[2] == "orange" for box, s in zip(boxes, scores))
    return row


def summarize(frames, rows):
    """Каждый кадр имеет одинаковый вес. У отсутствующего класса доля равна нулю."""
    totals, shares, top3, first = Counter(), Counter(), Counter(), Counter()
    for boxes, row in zip(frames, rows):
        counts = Counter(name for _, _, name in boxes)
        totals.update(counts)
        shares.update({name: count / len(boxes) for name, count in counts.items()})
        top3.update(row[f"class_{j}"] for j in range(1, 4) if row[f"class_{j}"])
        if row["class_1"] and row["pct_1"] > row["pct_2"]:
            first[row["class_1"]] += 1
    n = len(rows)
    by_class = [
        {"class": name, "mean_pct": round(100 * value / n, 6), "boxes": totals[name],
         "top3_frames": top3[name], "sole_leader_frames": first[name]}
        for name, value in shares.most_common()
    ]
    total = sum(totals.values())
    kept = sum(r["boxes_ge025"] for r in rows)
    return {
        "frames": n, "empty_frames": sum(not b for b in frames), "boxes": total,
        "mean_boxes": round(total / n, 6), "classes": by_class,
        "orange_min_pct": min(r["orange_pct"] for r in rows),
        "orange_max_pct": max(r["orange_pct"] for r in rows),
        "min_leader_gap_pp": round(min(r["pct_1"] - r["pct_2"] for r in rows), 6),
        "check": {
            "min_confidence": CHECK, "boxes": kept,
            "below_cutoff_pct": round(100 * (total - kept) / max(1, total), 6),
            "mean_orange_per_frame": round(mean(r["orange_ge025"] for r in rows), 6),
            "frames_without_orange": sum(r["orange_ge025"] == 0 for r in rows),
        },
    }


def example(rows, stats):
    """Кадр из середины записи с типичной тройкой и долей лидера вблизи средней."""
    n = len(rows)
    top = stats["classes"][:3]
    if not top:
        return n // 2
    names = [entry["class"] for entry in top]
    typical = median(r["orange_ge025"] for r in rows)

    def difference(i):
        row = rows[i]
        shown = [row[f"class_{k}"] for k in (1, 2, 3) if row[f"class_{k}"]]
        return (shown != names, abs(row["orange_ge025"] - typical),
                abs(row["pct_1"] - top[0]["mean_pct"]), abs(i - n / 2))

    return min(range(n // 5, n - n // 5), key=difference)


def analyze(path, out):
    frames, scores = read_boxes(out / "boxes.csv")
    cap = open_video(path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        w, h = [int(cap.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
        if not frames or len(frames) != int(cap.get(cv2.CAP_PROP_FRAME_COUNT)):
            raise ValueError(f"{path.name} и boxes.csv не совпадают по числу кадров.")
        rows = [frame_stat(i, fps, b, scores[i]) for i, b in enumerate(frames)]
        stats = summarize(frames, rows)
        sample = example(rows, stats)
        stats.update(video=path.name, width=w, height=h, fps=fps, duration_s=len(rows)/fps,
                     model=MODEL, confidence=scale_fruit.CONF, example=rows[sample])
        with video_writer(out / "annotated.mp4", w, h, fps) as pipe:
            for i, boxes in enumerate(frames):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Ошибка чтения {path.name}, кадр {i}.")
                view = annotated(frame, boxes)
                pipe.write(view.tobytes())
                if i == sample:
                    filtered = [b for b, s in zip(boxes, scores[i]) if s >= CHECK]
                    save_image(out / "source.jpg", frame)
                    save_image(out / "detections.jpg", view)
                    save_image(out / "check.jpg", draw_boxes(frame, filtered))
    finally:
        cap.release()
    with (out / "frames.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(path.name, len(rows), "кадров,", stats["classes"][:3], flush=True)
    return rows


def comparison(out, data):
    for stem in ("source", "check"):
        pair = [cv2.imread(str(out / name / f"{stem}.jpg")) for name in VIDEOS]
        height = min(image.shape[0] for image in pair)
        pair = [cv2.resize(im, (round(im.shape[1] * height / im.shape[0]), height)) for im in pair]
        gap = np.full((height, 20, 3), 255, np.uint8)
        save_image(out / f"{stem}_pair.jpg", np.hstack((pair[0], gap, pair[1])))

    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    fig = Figure(figsize=(8, 3.9), dpi=200)
    axes = fig.subplots(2, 1, sharex=True)
    colors = ("#165C91", "#B53F16")
    labels = ("Без пакета", "В пакете")
    for rows, label, color in zip(data, labels, colors):
        time = [r["time_s"] for r in rows]
        for ax, key in zip(axes, ("orange_pct", "orange_ge025")):
            ax.plot(time, [r[key] for r in rows], lw=1, color=color, label=label)
    axes[0].set_title("Доля рамок orange при пороге 0,01, %", loc="left", fontsize=11, pad=6)
    lower = min(r["orange_pct"] for rows in data for r in rows)
    axes[0].set_ylim(max(0, min(60, lower // 10 * 10)), 102)
    axes[1].set_title("Число рамок orange с уверенностью от 0,25", loc="left", fontsize=11, pad=6)
    max_count = max(r["orange_ge025"] for rows in data for r in rows)
    axes[1].set_ylim(-0.3, max(15, max_count + 1))
    axes[1].set_xlabel("Время, с")
    axes[1].set_xlim(0, max(rows[-1]["time_s"] for rows in data))
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#888888")
        ax.tick_params(labelsize=9, length=3)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.grid(axis="y", color="#dedede", linewidth=0.6)
        ax.set_axisbelow(True)
    if max_count < 15:
        axes[1].set_yticks(range(0, 16, 3))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.885, bottom=0.125, hspace=0.5)
    legend = axes[0].legend(ncol=2, loc="lower right", bbox_to_anchor=(1, 1.01),
                            borderaxespad=0, frameon=False, fontsize=9)
    for line in legend.get_lines():
        line.set_linewidth(2)
    fig.savefig(out / "comparison.png", facecolor="white")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, default=ROOT / "videos")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--from-boxes", action="store_true", help="Использовать рассчитанные boxes.csv")
    args = parser.parse_args()
    paths = [args.videos / f"{name}.mp4" for name in VIDEOS]
    for video in paths:
        if not video.is_file():
            parser.error(f"Нет {video}. Выполните prepare_videos.py.")
    try:
        model = None if args.from_boxes else detector()
        data = []
        for video in paths:
            output = args.output / video.stem
            if model is not None:
                predict(video, model, output)
            data.append(analyze(video, output))
        comparison(args.output, data)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
