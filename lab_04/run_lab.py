"""Лабораторная № 4. Линейка, точка схода и проверка по калибровке трамвая."""

import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from vision import (
    FrameTransform, detect_vanishing_point, draw_detection, draw_ruler, ground_distance,
    read_calibration, tram_reference, view_angles,
)


LAB_DIR = Path(__file__).resolve().parent
RESULTS = LAB_DIR / "results"


def open_video(path):
    if not path.is_file():
        raise ValueError(f"Нет видео {path}. Для записи коридора сначала запустите prepare_videos.py.")
    capture = cv2.VideoCapture(str(path))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not capture.isOpened() or min(width, height, fps) <= 0 or not math.isfinite(fps):
        capture.release()
        raise ValueError(f"Не удалось прочитать параметры {path}.")
    return capture, (width, height), fps


def read_frame(capture, number):
    capture.set(cv2.CAP_PROP_POS_FRAMES, number)
    ok, frame = capture.read()
    if not ok:
        raise ValueError(f"Не удалось прочитать кадр {number}. Проверьте номер кадра.")
    return frame


def save_image(path, image):
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise ValueError(f"Не удалось сохранить {path.name}.")
    path.write_bytes(encoded.tobytes())


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def choose_frame(rows, frame_number, total_frames):
    valid = [row for row in rows if row["u_px"] is not None]
    if frame_number is not None:
        for row in valid:
            if row["frame"] == frame_number:
                return row, valid
        raise ValueError(f"На кадре {frame_number} нет точки схода или он вне записи.")
    if not valid:
        raise ValueError("Точка схода не найдена. Проверьте видимость продольных линий или настройку --canny.")

    points = np.array([(row["u_px"], row["v_px"]) for row in valid])
    middle = np.median(points, axis=0)
    central = [row for row in valid if 0.2 * total_frames <= row["frame"] <= 0.8 * total_frames]
    selected = min(central or valid, key=lambda row: math.hypot(row["u_px"] - middle[0], row["v_px"] - middle[1]))
    return selected, valid


def spread(valid):
    statistics = {}
    for key in ("u_px", "v_px", "pitch_deg", "horizontal_deg"):
        values = np.array([row[key] for row in valid])
        statistics[key] = {
            "median": float(np.median(values)),
            "std": float(np.std(values)),
            "percentile_05": float(np.percentile(values, 5)),
            "percentile_95": float(np.percentile(values, 95)),
        }
    return statistics


def analyze_video(path, label, calibration, frame_number, args, output):
    capture, source_size, fps = open_video(path)
    rows = []
    count = 0
    try:
        transform = FrameTransform(calibration, source_size, args.width, args.rotation)
        while capture.grab():
            index = count
            count += 1
            if index % args.step and index != frame_number:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                continue
            detection = detect_vanishing_point(transform.apply(frame), args.canny)
            row = {
                "frame": index, "time_s": index / fps,
                "lines": len(detection.segments), "inliers": int(detection.inliers.sum()),
                "u_px": None, "v_px": None, "pitch_deg": None, "horizontal_deg": None,
            }
            if detection.point is not None:
                row["u_px"], row["v_px"] = map(float, detection.point)
                row["pitch_deg"], row["horizontal_deg"] = view_angles(detection.point, transform.matrix)
            rows.append(row)

        try:
            selected, valid = choose_frame(rows, frame_number, count)
        except ValueError as error:
            raise ValueError(f"{path.name}: {error}") from error
        image = transform.apply(read_frame(capture, selected["frame"]))
    finally:
        capture.release()

    with (output / f"{label}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    detection = detect_vanishing_point(image, args.canny)
    angles = [
        f"Frame {selected['frame']}  Time {selected['time_s']:.2f} s",
        f"Pitch {selected['pitch_deg']:+.2f} deg",
        f"Horizontal {selected['horizontal_deg']:+.2f} deg",
    ]
    save_image(output / f"{label}_vp.jpg", draw_detection(image, detection, angles))
    save_image(output / f"{label}_edges.jpg", detection.edges)
    info = {
        "file": str(path.resolve()), "fps": fps, "duration_s": count / fps,
        "source_size": source_size, "image_size": transform.size, "frames": count,
        "sampled_frames": len(rows), "detected_frames": len(valid), "selected_frame": selected,
        "rotation_clockwise_deg": transform.rotation, "rotation_assumed": transform.assumed_rotation,
        "camera_matrix": transform.matrix.tolist(), "variation": spread(valid),
    }
    print(f"{path.name}: точка схода на {len(valid)} из {len(rows)} обработанных кадров.")
    return image, transform.matrix, info


def pick_marker(image):
    window = "Click floor marker, then Enter"
    selected = None

    def on_click(event, x, y, _flags, _data):
        nonlocal selected
        if event == cv2.EVENT_LBUTTONDOWN:
            selected = (x, y)

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, on_click)
    try:
        while True:
            canvas = image.copy()
            if selected is not None:
                cv2.drawMarker(canvas, selected, (0, 255, 255), cv2.MARKER_CROSS, 19, 2)
            cv2.imshow(window, canvas)
            key = cv2.waitKey(35) & 0xFF
            if selected is not None and key in (10, 13):
                return selected
            if key in (27, ord("q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                raise ValueError("Выбор метки отменён. Можно задать её координаты через --mark X Y.")
    finally:
        cv2.destroyAllWindows()


def run_corridor(args, output):
    source = args.calib
    if source is None:
        local = LAB_DIR / "phone.yml"
        source = local if local.is_file() else LAB_DIR.parent / "lab_01" / "results" / "calibration.yml"
    calibration = read_calibration(source)
    still, still_matrix, still_info = analyze_video(args.still, "still", calibration, args.still_frame, args, output)
    move, move_matrix, move_info = analyze_video(args.move, "move", calibration, args.move_frame, args, output)

    variation = still_info["variation"]
    still_point = (variation["u_px"]["median"], variation["v_px"]["median"])
    pitch = math.radians(view_angles(still_point, still_matrix)[0])
    row = move_info["selected_frame"]
    move_point = (row["u_px"], row["v_px"])
    move_pitch = math.radians(row["pitch_deg"])
    save_image(output / "still_marker_input.jpg", still)
    mark = pick_marker(still) if args.pick_mark else args.mark
    measurement = None
    if mark is not None:
        frame_height, frame_width = still.shape[:2]
        if not (0 <= mark[0] < frame_width and 0 <= mark[1] < frame_height):
            raise ValueError(f"Координаты метки вне кадра {frame_width}×{frame_height}.")
        estimated = ground_distance(mark, still_matrix, pitch, args.height)
        error = estimated - args.distance if args.distance is not None else None
        measurement = {
            "marker_px": mark, "frame": still_info["selected_frame"]["frame"],
            "estimated_m": estimated, "tape_m": args.distance, "signed_error_m": error,
            "absolute_error_m": abs(error) if error is not None else None,
            "relative_error_percent": 100 * abs(error) / args.distance if error is not None else None,
        }
        print(f"Дистанция по видео: {estimated:.2f} м.")
    for name, image, point, matrix, angle in (
        ("still", still, still_point, still_matrix, pitch), ("move", move, move_point, move_matrix, move_pitch),
    ):
        ruler = draw_ruler(image, point, matrix, angle, args.height, args.ruler_max,
                           mark if name == "still" else None, args.distance)
        save_image(output / f"{name}_ruler.jpg", ruler)
    write_json(output / "summary.json", {
        "calibration": str(source.resolve()), "calibration_size": calibration.size,
        "height_m": args.height, "canny": args.canny, "sampling_step": args.step,
        "ruler_pitch_still_deg": math.degrees(pitch), "measurement": measurement,
        "still": still_info, "move": move_info,
    })


def run_tram(args, output):
    calibration = read_calibration(args.calib)
    if args.image:
        frame = cv2.imdecode(np.frombuffer(args.image.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Не удалось прочитать изображение {args.image}.")
        source_size = frame.shape[1::-1]
        transform = FrameTransform(calibration, source_size, args.width, rotation="0", undistort=False)
        image = transform.apply(frame)
        source = args.image
        time = args.time
        frame_number = None
    else:
        capture, source_size, fps = open_video(args.video)
        try:
            transform = FrameTransform(calibration, source_size, args.width, rotation="0", undistort=False)
            image = transform.apply(read_frame(capture, args.frame))
        finally:
            capture.release()
        source = args.video
        time = args.frame / fps
        frame_number = args.frame
    detection = detect_vanishing_point(image, args.canny)
    if detection.point is None:
        raise ValueError("В контрольном кадре точка схода не найдена. Проверьте кадр и пороги --canny.")
    reference = tram_reference(calibration, transform.matrix)
    pitch, horizontal = view_angles(detection.point, transform.matrix)
    reference_pitch, reference_horizontal = view_angles(reference, transform.matrix)
    labels = [] if args.image else [
        f"Tram frame {args.frame}",
        f"Pitch {pitch:+.2f} deg  Reference {reference_pitch:+.2f} deg",
        f"Horizontal {horizontal:+.2f} deg  Reference {reference_horizontal:+.2f} deg",
    ]
    save_image(output / "vanishing_point.jpg", draw_detection(image, detection, labels, reference))
    write_json(output / "summary.json", {
        "file": str(source.resolve()), "calibration": str(args.calib.resolve()), "frame": frame_number,
        "time_s": time, "source_size": source_size, "image_size": transform.size,
        "lines": len(detection.segments), "inliers": int(detection.inliers.sum()),
        "point_px": detection.point.tolist(), "reference_px": reference.tolist(),
        "pitch_deg": {"detected": pitch, "calibrated": reference_pitch, "error": pitch - reference_pitch},
        "horizontal_deg": {"detected": horizontal, "calibrated": reference_horizontal,
                           "error": horizontal - reference_horizontal},
    })


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    corridor = subcommands.add_parser("corridor", help="Два своих видео с телефона")
    corridor.add_argument("--still", type=Path, default=LAB_DIR / "videos" / "still.avi")
    corridor.add_argument("--move", type=Path, default=LAB_DIR / "videos" / "move.avi")
    corridor.add_argument("--height", type=float, required=True, help="Высота объектива, м")
    corridor.add_argument("--distance", type=float, help="Дистанция до метки по рулетке, м")
    corridor.add_argument("--rotation", choices=("auto", "0", "90", "180", "270"), default="auto",
                          help="Поворот от ориентации калибровки к ориентации видео по часовой стрелке")
    chooser = corridor.add_mutually_exclusive_group()
    chooser.add_argument("--mark", type=int, nargs=2, metavar=("X", "Y"), help="Метка в still_marker_input.jpg")
    chooser.add_argument("--pick-mark", action="store_true", help="Выбрать метку мышью и нажать Enter")
    corridor.add_argument("--still-frame", type=int, help="Номер кадра для иллюстрации и выбора метки")
    corridor.add_argument("--move-frame", type=int, help="Номер кадра для иллюстрации движения")
    corridor.add_argument("--step", type=int, default=3, help="Шаг обработки кадров")
    corridor.add_argument("--ruler-max", type=int, default=3, help="Последнее деление линейки, м")

    tram = subcommands.add_parser("tram", help="Контрольный ролик с известной позой камеры")
    tram_source = tram.add_mutually_exclusive_group()
    tram_source.add_argument("--video", type=Path, default=LAB_DIR / "data" / "city" / "trm.169.007.avi")
    tram_source.add_argument("--image", type=Path, help="Готовый кадр и матрица K в его координатах")
    tram.add_argument("--frame", type=int, default=150)
    tram.add_argument("--time", type=float, help="Время готового кадра в исходном видео, с")
    for command in (corridor, tram):
        command.add_argument("--calib", type=Path, help="Калибровка OpenCV YAML")
        command.add_argument("--width", type=int, default=960, help="Максимальная ширина обрабатываемого кадра")
        command.add_argument("--canny", type=int, nargs=2, default=(40, 160), metavar=("LOW", "HIGH"))
        command.add_argument("--output", type=Path)

    args = parser.parse_args()
    low, high = args.canny
    if not (0 <= low < high <= 255) or args.width < 160:
        parser.error("Нужны ширина от 160 px и пороги Кэнни 0 <= LOW < HIGH <= 255.")
    if args.command == "corridor":
        measurements = (args.height, args.distance) if args.distance is not None else (args.height,)
        if any(value <= 0 or not math.isfinite(value) for value in measurements):
            parser.error("Высота и дистанция должны быть конечными положительными числами.")
        if args.step < 1 or args.ruler_max < 1:
            parser.error("Шаг кадров и предел линейки должны быть положительными.")
        if any(number is not None and number < 0 for number in (args.still_frame, args.move_frame)):
            parser.error("Нумерация кадров начинается с нуля.")
    else:
        args.calib = args.calib or LAB_DIR / "data" / "city" / "leftImage.yml"
        if args.frame < 0:
            parser.error("Нумерация кадров начинается с нуля.")
        if args.time is not None and (args.image is None or args.time < 0 or not math.isfinite(args.time)):
            parser.error("--time задаётся для готового кадра и должно быть неотрицательным числом.")
    return args


def main():
    args = parse_args()
    output = args.output or RESULTS / args.command
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as temporary:
            staged = Path(temporary)
            handler = run_corridor if args.command == "corridor" else run_tram
            handler(args, staged)
            output.mkdir(exist_ok=True)
            for path in staged.iterdir():
                path.replace(output / path.name)
    except (OSError, ValueError, cv2.error) as error:
        raise SystemExit(str(error)) from error
    print(f"Результаты сохранены в {output}")


if __name__ == "__main__":
    main()
