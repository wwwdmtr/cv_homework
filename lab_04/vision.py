"""Калибровка, поиск точки схода и пересечение луча с плоскостью пола."""

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Calibration:
    matrix: np.ndarray
    distortion: np.ndarray | None
    size: tuple[int, int] | None
    rotation: np.ndarray | None


def read_calibration(path):
    if not path.is_file():
        raise ValueError(f"Нет калибровки {path}. Укажите путь через --calib.")
    storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not storage.isOpened():
        raise ValueError(f"Не удалось прочитать калибровку {path}.")
    try:
        camera = storage.getNode("K").mat()
        distortion = storage.getNode("D").mat()
        euler = storage.getNode("r").mat()
        width = int(storage.getNode("image_width").real())
        height = int(storage.getNode("image_height").real())
        size = storage.getNode("sz")
        if (width <= 0 or height <= 0) and size.isSeq() and size.size() == 2:
            width, height = (int(size.at(index).real()) for index in range(2))
    finally:
        storage.release()
    if camera is None or camera.shape != (3, 3) or not np.isfinite(camera).all():
        raise ValueError(f"В {path} нужна корректная матрица K размером 3×3.")
    if camera[0, 0] <= 0 or camera[1, 1] <= 0:
        raise ValueError(f"В {path} фокусные расстояния должны быть положительными.")
    return Calibration(camera, distortion, (width, height) if width > 0 and height > 0 else None, euler)


def rotate_frame(image, clockwise):
    rotations = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    return cv2.rotate(image, rotations[clockwise]) if clockwise else image


def rotate_intrinsics(matrix, size, clockwise):
    width, height = size
    fx, fy = matrix[0, 0], matrix[1, 1]
    cx, cy = matrix[0, 2], matrix[1, 2]
    if clockwise == 90:
        fx, fy, cx, cy = fy, fx, height - 1 - cy, cx
    elif clockwise == 180:
        cx, cy = width - 1 - cx, height - 1 - cy
    elif clockwise == 270:
        fx, fy, cx, cy = fy, fx, cy, width - 1 - cx
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)


class FrameTransform:
    """Согласует K и дисторсию с ориентацией и размером обработанного кадра."""

    def __init__(self, calibration, source_size, max_width, rotation="auto", undistort=True):
        source_width, source_height = source_size
        factor = min(1.0, max_width / source_width)
        self.size = (round(source_width * factor), round(source_height * factor))
        self.rotation = 0 if rotation == "auto" else int(rotation)
        self.assumed_rotation = False
        if rotation == "auto" and calibration.size:
            calibration_width, calibration_height = calibration.size
            if (source_width < source_height) != (calibration_width < calibration_height):
                self.rotation = 90
                self.assumed_rotation = True

        calibration_orientation = self.size[::-1] if self.rotation in (90, 270) else self.size
        base_width, base_height = calibration.size or source_size
        if calibration.size is None and self.rotation in (90, 270):
            base_width, base_height = source_size[::-1]
        w, h = calibration_orientation
        camera = calibration.matrix.astype(float).copy()
        camera[0] *= w / base_width
        camera[1] *= h / base_height
        distortion = calibration.distortion
        self.maps = None
        if undistort and distortion is not None and np.any(distortion):
            adjusted, _ = cv2.getOptimalNewCameraMatrix(camera, distortion, (w, h), 0, (w, h))
            self.maps = cv2.initUndistortRectifyMap(camera, distortion, None, adjusted, (w, h), cv2.CV_16SC2)
            camera = adjusted
        self.matrix = rotate_intrinsics(camera, (w, h), self.rotation)

    def apply(self, frame):
        if frame.shape[1::-1] != self.size:
            frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        if self.maps is not None:
            frame = rotate_frame(frame, -self.rotation % 360)
            frame = cv2.remap(frame, *self.maps, interpolation=cv2.INTER_LINEAR)
            frame = rotate_frame(frame, self.rotation)
        return frame


@dataclass
class Detection:
    edges: np.ndarray
    segments: np.ndarray
    inliers: np.ndarray
    point: np.ndarray | None


def detect_vanishing_point(frame, canny):
    """Кэнни, отрезки Хафа и проверка пересечений всех непараллельных пар."""
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1), *canny)
    segments = cv2.HoughLinesP(
        edges, 1, np.pi / 180, max(24, width // 24),
        minLineLength=max(24, width // 22), maxLineGap=max(8, width // 45),
    )
    if segments is None:
        return Detection(edges, np.empty((0, 4), dtype=int), np.empty(0, dtype=bool), None)

    segments = segments[:, 0]
    delta = (segments[:, 2:] - segments[:, :2]).astype(float)
    angles = np.degrees(np.arctan2(np.abs(delta[:, 1]), np.abs(delta[:, 0])))
    keep = (angles >= 4) & (angles <= 86)
    segments, delta = segments[keep], delta[keep]
    lengths = np.linalg.norm(delta, axis=1)
    longest = np.argsort(-lengths, kind="stable")[:24]
    segments, delta, lengths = segments[longest], delta[longest], lengths[longest]
    detection = Detection(edges, segments, np.zeros(len(segments), dtype=bool), None)
    if len(segments) < 2:
        return detection

    normals = np.column_stack((delta[:, 1], -delta[:, 0])) / lengths[:, None]
    offsets = -np.sum(normals * segments[:, :2], axis=1)
    lines = np.column_stack((normals, offsets))
    left, right = np.triu_indices(len(lines), k=1)
    intersections = np.cross(lines[left], lines[right])
    intersections = intersections[np.abs(intersections[:, 2]) >= math.sin(math.radians(8))]
    points = intersections[:, :2] / intersections[:, 2:]
    points = points[
        (points[:, 0] >= -0.25 * width) & (points[:, 0] <= 1.25 * width)
        & (points[:, 1] >= -0.50 * height) & (points[:, 1] <= 1.10 * height)
    ]
    if not len(points):
        return detection

    tolerance = max(4.0, width * 0.008)
    distances = np.abs(points @ normals.T + offsets)
    centers = (segments[:, :2] + segments[:, 2:]) / 2
    below = centers[None, :, 1] > points[:, None, 1]
    inliers = (distances <= tolerance) & below
    left = centers[None, :, 0] < points[:, None, 0] - tolerance
    right = centers[None, :, 0] > points[:, None, 0] + tolerance
    bilateral = (inliers & left).any(axis=1) & (inliers & right).any(axis=1)
    if not bilateral.any():
        return detection

    residuals = np.sum(np.minimum(distances, tolerance) ** 2, axis=1)
    best = np.lexsort((residuals, -(inliers @ lengths), -inliers.sum(axis=1), ~bilateral))[0]
    fit = inliers[best]
    point, _, _, _ = np.linalg.lstsq(normals[fit], -offsets[fit], rcond=None)
    detection.point = point if np.linalg.norm(point - points[best]) <= 3 * tolerance else points[best]
    detection.inliers = (np.abs(normals @ detection.point + offsets) <= tolerance) & (centers[:, 1] > detection.point[1])
    return detection


def view_angles(point, camera):
    """Тангаж вниз и горизонтальное отклонение вправо в градусах."""
    u, v = point
    return (
        math.degrees(math.atan2(camera[1, 2] - v, camera[1, 1])),
        math.degrees(math.atan2(u - camera[0, 2], camera[0, 0])),
    )


def tram_reference(calibration, camera):
    """Проекция направления пути (ось Y), с соглашением осей cv_book/srccam."""
    if calibration.rotation is None or calibration.rotation.size != 3:
        raise ValueError("Для контрольного ролика в leftImage.yml нужны три угла r в радианах.")
    rx, ry, rz = calibration.rotation.reshape(3)
    sx, sy, sz = np.sin([rx, ry, rz])
    cx, cy, cz = np.cos([rx, ry, rz])
    x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    right, forward, up = (z @ y @ x).T[:, 1]
    if forward <= 0:
        raise ValueError("По калибровке направление пути находится за камерой.")
    ray = camera @ [right, -up, forward]
    return ray[:2] / ray[2]


def ground_distance(point, camera, pitch, height):
    x = (point[0] - camera[0, 2]) / camera[0, 0]
    y = (point[1] - camera[1, 2]) / camera[1, 1]
    sine, cosine = math.sin(pitch), math.cos(pitch)
    down = sine + y * cosine
    if down <= 1e-6:
        raise ValueError("Точка на горизонте или выше. Выберите метку на полу.")
    return height * math.hypot(x, cosine - y * sine) / down


def project_ground(x, forward, camera, pitch, height):
    sine, cosine = math.sin(pitch), math.cos(pitch)
    depth = forward * cosine + height * sine
    if depth <= 1e-6:
        return None
    down = height * cosine - forward * sine
    return camera[0, 0] * x / depth + camera[0, 2], camera[1, 1] * down / depth + camera[1, 2]


def pixel(point):
    return tuple(int(round(value)) for value in point)


def draw_panel(image, labels):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.39, min(0.65, image.shape[1] / 1500))
    box_width = max(cv2.getTextSize(label, font, scale, 1)[0][0] for label in labels)
    cv2.rectangle(image, (7, 7), (22 + box_width, 15 + 23 * len(labels)), (22, 22, 22), -1)
    for index, label in enumerate(labels):
        cv2.putText(image, label, (14, 26 + 23 * index), font, scale, (255, 255, 255), 1, cv2.LINE_AA)


def draw_detection(frame, detection, labels, reference=None):
    point = detection.point
    width = frame.shape[1]
    top = max(0, 27 - math.floor(point[1])) if point is not None and point[1] < 0 else 0
    result = cv2.copyMakeBorder(frame, top, 0, 0, 0, cv2.BORDER_CONSTANT, value=(240, 240, 240))
    offset = np.array([0, top])
    for segment, inlier in zip(detection.segments, detection.inliers):
        color = (65, 220, 65) if inlier else (130, 130, 130)
        start, end = segment[:2], segment[2:]
        if top and inlier:
            delta = end - start
            edge_x = start[0] - start[1] * delta[0] / delta[1]
            extended_x = start[0] + (point[1] - start[1]) * delta[0] / delta[1]
            cv2.line(result, pixel((edge_x, top)), pixel((extended_x, point[1] + top)),
                     (113, 179, 113), 1, cv2.LINE_AA)
        cv2.line(result, pixel(start + offset), pixel(end + offset), color, 2, cv2.LINE_AA)
    if point is not None:
        cv2.circle(result, pixel(point + offset), 6, (30, 45, 245), -1, cv2.LINE_AA)
    if top:
        cv2.line(result, (0, top), (width - 1, top), (170, 170, 170), 1, cv2.LINE_AA)
        labels = [*labels, f"VP {abs(point[1]):.0f} px above frame"]
    if reference is not None:
        cv2.circle(result, pixel(reference + offset), 8, (255, 110, 30), 2, cv2.LINE_AA)
    if labels:
        draw_panel(result, labels)
    return result


def draw_ruler(frame, point, camera, pitch, height, max_meters, mark=None, measured=None):
    result = frame.copy()
    horizon = pixel(point)[1]
    cv2.line(result, (0, horizon), (frame.shape[1] - 1, horizon), (30, 55, 240), 2, cv2.LINE_AA)
    color = (20, 220, 255)
    for distance in range(1, max_meters + 1):
        left, right = (project_ground(x, distance, camera, pitch, height) for x in (-0.33, 0.33))
        if left is None or right is None:
            continue
        left, right = pixel(left), pixel(right)
        shadow = (72, 81, 92)
        label = f"{distance} m"
        origin = (right[0] + 8, min(right[1] + 4, frame.shape[0] - 8))
        cv2.line(result, left, right, shadow, 4, cv2.LINE_AA)
        cv2.line(result, left, right, color, 2, cv2.LINE_AA)
        cv2.putText(result, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, shadow, 3, cv2.LINE_AA)
        cv2.putText(result, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    labels = [f"Camera height: {height:.2f} m", f"Pitch: {math.degrees(pitch):+.2f} deg"]
    if horizon < 0:
        labels.append(f"Horizon {abs(horizon)} px above frame")
    elif horizon >= frame.shape[0]:
        labels.append("Horizon below frame")
    if mark is not None:
        distance = ground_distance(mark, camera, pitch, height)
        cv2.drawMarker(result, pixel(mark), (255, 220, 35), cv2.MARKER_CROSS, 19, 2, cv2.LINE_AA)
        labels.append(f"Video: {distance:.2f} m")
        if measured is not None:
            labels.append(f"Tape: {measured:.2f} m  Error: {distance - measured:+.2f} m")
    draw_panel(result, labels)
    return result
