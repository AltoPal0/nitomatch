"""The padel court and the camera that films it.

Court metres: x across (0..10, left to right as the camera sees it), y along (0..20, the camera's end first, the net
at 10), z up. End 0 is the camera's, end 1 the other one.

Club cameras sit behind the back glass with a very wide lens: the lines are clearly curved, so four corners and a
homography are not enough. The camera is fitted from named marks of the court with a division lens model, as
football does for venue cameras (written again here: a sport imports no other sport's code).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

WIDTH, LENGTH, NET_Y = 10.0, 20.0, 10.0
SERVICE = 6.95  # service line, from the net
PAST = 0.20  # the centre line goes on this far behind the service line
NET_CENTRE_H = 0.88

NEAR_SERVICE, FAR_SERVICE = NET_Y - SERVICE, NET_Y + SERVICE

# Marks a person can point at on a picture. NaN: anywhere along that direction (a point on the foot of a side wall).
MARKS: dict[str, tuple[float, float, float]] = {
    "near_service_left": (0, NEAR_SERVICE, 0),
    "near_service_centre": (WIDTH / 2, NEAR_SERVICE, 0),
    "near_service_right": (WIDTH, NEAR_SERVICE, 0),
    "near_centre_line_end": (WIDTH / 2, NEAR_SERVICE - PAST, 0),
    "net_centre_foot": (WIDTH / 2, NET_Y, 0),
    "net_centre_top": (WIDTH / 2, NET_Y, NET_CENTRE_H),
    "far_service_left": (0, FAR_SERVICE, 0),
    "far_service_centre": (WIDTH / 2, FAR_SERVICE, 0),
    "far_service_right": (WIDTH, FAR_SERVICE, 0),
    "far_corner_left": (0, LENGTH, 0),
    "far_corner_right": (WIDTH, LENGTH, 0),
}


@dataclass
class Camera:
    width: int
    height: int
    focal: float  # over the half diagonal of the picture
    k1: float  # division model, below 0 for a barrel
    k2: float
    rvec: np.ndarray
    centre: np.ndarray  # where the camera is, court metres
    error_px: float = 0.0  # of the fit, median over the marks

    @property
    def _half(self) -> float:
        return float(np.hypot(self.width, self.height) / 2)

    def rays(self, uv) -> np.ndarray:
        """Direction of each pixel (N, 2) in the court's frame (N, 3)."""
        q = (np.asarray(uv, float).reshape(-1, 2) - [self.width / 2, self.height / 2]) / self._half
        r2 = (q**2).sum(1, keepdims=True)
        q = q / (1 + self.k1 * r2 + self.k2 * r2**2)
        return np.c_[q / self.focal, np.ones(len(q))] @ Rotation.from_rotvec(self.rvec).as_matrix()

    def to_court(self, uv, z: float = 0.0) -> np.ndarray:
        """Pixels -> court metres (N, 2), for points at height z. NaN at the horizon and above."""
        d = self.rays(uv)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (z - self.centre[2]) / d[:, 2]
            out = self.centre[:2] + s[:, None] * d[:, :2]
        out[~(s > 0)] = np.nan
        return out

    def project(self, p) -> np.ndarray:
        """Court points (N, 3) -> pixels (N, 2). NaN behind the camera."""
        c = (np.asarray(p, float).reshape(-1, 3) - self.centre) @ Rotation.from_rotvec(self.rvec).as_matrix().T
        with np.errstate(divide="ignore", invalid="ignore"):
            u = c[:, :2] / c[:, 2:] * self.focal
        ru = np.linalg.norm(u, axis=1)
        r = ru / (1 + np.maximum(-self.k1, 0) * ru)  # inverse of r / (1 + k1 r2 + k2 r4), by Newton's steps
        for _ in range(12):
            d = 1 + self.k1 * r**2 + self.k2 * r**4
            slope = (1 - self.k1 * r**2 - 3 * self.k2 * r**4) / d**2
            r = np.clip(r - (r / d - ru) / np.where(np.abs(slope) < 1e-6, 1e-6, slope), 0, 3)
        out = u * (r / np.maximum(ru, 1e-9))[:, None] * self._half + [self.width / 2, self.height / 2]
        out[~(c[:, 2] > 0)] = np.nan
        return out

    def to_dict(self) -> dict:
        d = {k: getattr(self, k) for k in ("width", "height", "focal", "k1", "k2", "error_px")}
        return {**d, "rvec": self.rvec.tolist(), "centre": self.centre.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> Camera:
        return cls(**{**d, "rvec": np.array(d["rvec"], float), "centre": np.array(d["centre"], float)})


def fit_camera(marks: dict[str, list[float]], width: int, height: int, walls: dict | None = None) -> Camera:
    """The camera from pixels of MARKS. `walls`: {"left": [[u, v], ...], "right": [...]}, points along the foot of
    the side walls, which tell the lens near the edges of the picture, where the court has no mark."""
    unknown = set(marks) - set(MARKS)
    if unknown:
        raise ValueError(f"unknown marks: {sorted(unknown)}")
    if len(marks) < 6:
        raise ValueError("at least 6 marks of the court are needed")
    obj = np.array([MARKS[k] for k in marks], float)
    img = np.array([marks[k] for k in marks], float)
    sides = [(0.0, p) for p in (walls or {}).get("left", [])] + [(WIDTH, p) for p in (walls or {}).get("right", [])]
    wall_x, wall_uv = np.array([s[0] for s in sides]), np.array([s[1] for s in sides], float).reshape(-1, 2)

    def cam(th) -> Camera:
        return Camera(width, height, float(np.exp(th[0])), th[1], th[2], th[3:6], th[6:9])

    def residuals(th):
        c = cam(th)
        r = np.nan_to_num(c.project(obj) - img, nan=500.0).ravel()
        if len(wall_x):
            g = c.to_court(wall_uv)
            # metres off the wall, in pixels at that place
            px = c.focal * c._half / np.maximum(np.linalg.norm(np.nan_to_num(g) - c.centre[:2], axis=1), 1.0)
            r = np.r_[r, np.nan_to_num((g[:, 0] - wall_x) * px, nan=500.0)]
        return np.r_[r, th[2] * 5]  # k2 only when the marks ask for it

    best = None
    for f in (0.5, 0.7, 1.0):
        for h in (3.0, 5.0):
            down = np.arctan2(h, 11.0)
            # x right, y down, z forward when looking along +y, tilted down
            m = np.array([[1, 0, 0], [0, -np.sin(down), -np.cos(down)], [0, np.cos(down), -np.sin(down)]])
            th = np.r_[np.log(f), -0.2, 0.0, Rotation.from_matrix(m).as_rotvec(), WIDTH / 2, -1.5, h]
            got = least_squares(residuals, th, loss="soft_l1", f_scale=3.0, x_scale="jac", max_nfev=300)
            if best is None or got.cost < best.cost:
                best = got
    c = cam(best.x)
    c.error_px = float(np.median(np.linalg.norm(c.project(obj) - img, axis=1)))
    return c
