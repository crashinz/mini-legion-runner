"""Register visible scenery to a static game map without reading process memory."""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass
class MapView:
    screen_to_map: np.ndarray
    walkable: np.ndarray
    inliers: int
    error: float
    background: np.ndarray | None = None


def registration_mask(size, panel):
    """Use scenery, including walls, while excluding moving interface elements."""
    w, h = size
    mask = np.zeros((h, w), np.uint8)
    mask[round(.16*h):round(.76*h), :] = 255
    mask[:round(.43*h), round(.66*w):] = 0
    mask[round(.43*h):round(.54*h), :round(.16*w)] = 0
    mask[round(.29*h):round(.41*h), round(.80*w):] = 0
    mask[round(.55*h):, round(.77*w):] = 0
    left, top, right, bottom = [round(v*(w if i % 2 == 0 else h)) for i, v in enumerate(panel)]
    mask[max(0, top-55):min(h, bottom+15), :min(w, right+15)] = 0
    return mask


def valid_transform(source, target, matrix, inliers):
    """Require a well-supported, unrotated camera fit in several parts of the view."""
    if matrix is None or inliers is None or not np.isfinite(matrix).all():
        return None
    selected = inliers.ravel().astype(bool)
    count = int(selected.sum())
    if count < 18 or count < len(source)*.45:
        return None
    a, b = matrix[0, 0], matrix[1, 0]
    scale = math.hypot(a, b)
    if not .35 <= scale <= 3.0 or abs(math.degrees(math.atan2(b, a))) > 1.0:
        return None
    points = source[selected]
    if np.ptp(points[:, 0]) < 130 or np.ptp(points[:, 1]) < 150:
        return None
    projected = points @ matrix[:, :2].T + matrix[:, 2]
    error = float(np.median(np.linalg.norm(projected-target[selected], axis=1))/scale)
    if error > 2.5:
        return None
    return count, error


def project_walkable(grid, cell_size, world_size, matrix, size):
    """Project collision cells, clipping the partial cells at the map boundary."""
    w, h = size
    yy, xx = np.indices((h, w), dtype=np.float32)
    mx = matrix[0, 0]*xx + matrix[0, 1]*yy + matrix[0, 2]
    my = matrix[1, 0]*xx + matrix[1, 1]*yy + matrix[1, 2]
    cx = np.floor(mx/cell_size[0]).astype(np.int32)
    cy = np.floor(my/cell_size[1]).astype(np.int32)
    valid = ((mx >= 0) & (my >= 0) & (mx < world_size[0]) & (my < world_size[1]) &
             (cx >= 0) & (cy >= 0) & (cx < grid.shape[1]) & (cy < grid.shape[0]))
    result = np.zeros((h, w), np.uint8)
    result[valid] = grid[cy[valid], cx[valid]].astype(np.uint8)*255
    return result


class MapNavigator:
    def __init__(self, path):
        from pathlib import Path
        path=Path(path)
        with np.load(path, allow_pickle=False) as data:
            self.points = data['points'].astype(np.float32)
            self.descriptors = data['descriptors'].astype(np.float32)
            self.grid = data['walkable'].astype(bool)
            self.cell_size = data['cell_size']
            self.world_size = data['world_size']
        from PIL import Image
        colour_path=path.with_name(path.stem+'-colour.webp')
        self.colour=np.asarray(Image.open(colour_path).convert('RGB')) if colour_path.exists() else None
        self.detector = cv2.SIFT_create(nfeatures=2600, contrastThreshold=.04)
        self.full_detector = cv2.SIFT_create(nfeatures=5000, contrastThreshold=.04)
        self.matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=50))
        self.matcher.add([self.descriptors])
        self.matcher.train()

    def locate(self, image, panel):
        gray = cv2.cvtColor(np.asarray(image.convert('RGB')), cv2.COLOR_RGB2GRAY)
        mask = registration_mask(image.size, panel)
        # Small frames closely match the reference feature scale. Full-size fallback
        # handles zoom changes and scenes whose small features disappear on resize.
        for factor in (.6, 1.0):
            small = cv2.resize(gray, None, fx=factor, fy=factor)
            small_mask = cv2.resize(mask, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
            detector=self.detector if factor<1 else self.full_detector
            keys, descriptors = detector.detectAndCompute(small, small_mask)
            if descriptors is None or len(keys) < 18:
                continue
            pairs = self.matcher.knnMatch(descriptors, k=2)
            good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < .7*pair[1].distance]
            if len(good) < 18:
                continue
            source = np.float32([keys[m.queryIdx].pt for m in good])/factor
            target = self.points[[m.trainIdx for m in good]]
            matrix, inliers = cv2.estimateAffinePartial2D(
                source, target, method=cv2.RANSAC, ransacReprojThreshold=4,
                maxIters=2000, confidence=.995)
            quality = valid_transform(source, target, matrix, inliers)
            if quality is None:
                continue
            walkable = project_walkable(self.grid, self.cell_size, self.world_size, matrix, image.size)
            background=None
            if self.colour is not None:
                yy,xx=np.indices((image.height,image.width),dtype=np.float32)
                mx=(matrix[0,0]*xx+matrix[0,1]*yy+matrix[0,2])*(self.colour.shape[1]/self.world_size[0])
                my=(matrix[1,0]*xx+matrix[1,1]*yy+matrix[1,2])*(self.colour.shape[0]/self.world_size[1])
                background=cv2.remap(self.colour,mx.astype(np.float32),my.astype(np.float32),cv2.INTER_LINEAR)
            return MapView(matrix, walkable, *quality, background)
        return None


def navigator_for_config(config):
    if config.get('avoidance_mode', 'Off') == 'Off':
        return None
    if config.get('catalog_id') not in ('f1002', 'S_f1002'):
        return None
    from .config import assets
    return MapNavigator(assets()/'navigation'/'snakebog.npz')
