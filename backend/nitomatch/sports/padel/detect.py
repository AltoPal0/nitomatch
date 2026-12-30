"""What the video shows, sample by sample: the people (feet in court metres) and what may be the ball.

Both are looked for twice: on the whole picture, and on a zoom of the far half, where a player is about 100 pixels
tall and the ball 4 pixels wide. The people seen through the far glass (the next court) and beside the court are
left out by where their feet are; the choice of the four players is players.py's.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from nitobad.cancel import checkpoint
from nitobad.config import MODELS_DIR

from .court import LENGTH, NET_Y, WIDTH, Camera

PEOPLE_HZ = 6.25  # positions a second: a player crosses less than a metre between two
OUTSIDE_M = 0.7  # feet read this far out of the court may still be a player's (the ankles are not on the ground)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
IN_W, IN_H = 512, 288  # WASB's input
LOW = 0.3


@dataclass
class People:
    """One row per person seen: sample index, court x, y, score, box (4), feet seen (1) or worked out from the rest
    of the body (0)."""

    hz: float
    n: int  # samples
    rows: np.ndarray  # (m, 9)


@dataclass
class Bodies:
    """Everybody the detector finds, before any choice: sample, from the zoom (1) or the whole picture (0), score,
    box (4), 17 body points (x, y, score). In pixels of the whole picture."""

    hz: float
    n: int
    rows: np.ndarray  # (m, 58)


def far_window(cam: Camera, aspect: float = IN_W / IN_H) -> tuple[int, int, int, int]:
    """The zoom on the far half: its floor and 3 m above it."""
    y = NET_Y - 0.5
    p = cam.project([[x, yy, z] for x in (0, WIDTH) for yy in (y, LENGTH) for z in (0, 3.0)])
    x0, y0, x1, y1 = p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()
    w, h = x1 - x0, y1 - y0
    w, h = max(w, h * aspect), max(h, w / aspect)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x0, y0 = max(0, cx - w / 2), max(0, cy - h / 2)
    return int(x0), int(y0), int(min(cam.width, x0 + w)), int(min(cam.height, y0 + h))


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Shared area over the smaller box."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / max(1e-6, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))


def man_sized(cam: Camera, xy: np.ndarray, box: np.ndarray) -> bool:
    """The near glass mirrors people walking behind the camera: ghosts, whose size does not fit the place on the
    court where their feet seem to be. A box cut by the edge of the picture cannot tell."""
    if box[3] >= cam.height - 3 or box[0] <= 2 or box[2] >= cam.width - 2:
        return True
    foot, head = cam.project([[*xy, 0.0], [*xy, 1.75]])
    tall = foot[1] - head[1]
    return bool(not np.isfinite(tall) or 0.5 < (box[3] - box[1]) / max(tall, 1.0) < 1.6)


def on_court(xy: np.ndarray) -> bool:
    x, y = xy
    return bool(-OUTSIDE_M <= x <= WIDTH + OUTSIDE_M and -1.5 <= y <= LENGTH + OUTSIDE_M)


# Height of body points over the ground, metres, and how far from the feet they are when leaning (weights)
HEAD, SHOULDERS, HIPS = (0, 1, 2, 3, 4), (5, 6), (11, 12)
HEIGHTS = ((HEAD, 1.60), (SHOULDERS, 1.40), (HIPS, 0.92))
SURE_POINT = 0.5


def from_body(cam: Camera, kpts: np.ndarray) -> np.ndarray | None:
    """Where somebody stands from the head, shoulders and hips, for the feet below the picture."""
    got = []
    for ids, z in HEIGHTS:
        k = kpts[list(ids)]
        inside = (k[:, 0] > 3) & (k[:, 0] < cam.width - 3) & (k[:, 1] > 3) & (k[:, 1] < cam.height - 3)
        k = k[(k[:, 2] > SURE_POINT) & inside]
        if len(k):
            got.append(cam.to_court(k[:, :2].mean(0), z)[0])
    got = [g for g in got if np.isfinite(g).all()]
    return np.median(got, axis=0) if got else None


def cut(cam: Camera, box: np.ndarray, kpts: np.ndarray) -> bool:
    """The feet are out of the picture: the box ends at its edge and no ankle is surely seen."""
    edge = box[3] >= cam.height - 4 or box[0] <= 3 or box[2] >= cam.width - 4
    ank = kpts[[15, 16]]
    seen = (ank[:, 2] > SURE_POINT) & (ank[:, 1] < cam.height - 8) & (ank[:, 0] > 8) & (ank[:, 0] < cam.width - 8)
    return bool(edge and not seen.any())


def placed(b: Bodies, cam: Camera) -> People:
    """The people on this court, once each, where they stand."""
    from nitobad.detect import foot_point

    rows: list = []
    by: dict[int, list] = {}
    for r in b.rows:
        by.setdefault(int(r[0]), []).append(r)
    for i, rs in sorted(by.items()):
        kept: list = []
        # the zoom reads the far half better; a player it cuts at the net is the whole picture's
        for r in sorted(rs, key=lambda r: -r[1]):
            far, box, kpts = r[1] > 0, r[3:7], r[7:].reshape(17, 3)
            if any(_overlap(box, k) > 0.6 for k in kept):
                continue
            hidden = not far and cut(cam, box, kpts)
            xy = from_body(cam, kpts) if hidden else cam.to_court(foot_point(box, kpts))[0]
            if xy is None or not np.isfinite(xy).all() or not on_court(xy) or (far and xy[1] < NET_Y + 0.3):
                continue
            if not hidden and not man_sized(cam, xy, box):
                continue
            kept.append(box)
            rows.append([i, *xy, r[2], *box, float(not hidden)])
    return People(b.hz, b.n, np.array(rows, np.float32).reshape(-1, 9))


def bodies(video: Path, cam: Camera, hz: float = PEOPLE_HZ, batch: int = 8, progress=None) -> Bodies:
    from nitobad.detect import PoseDetector

    det = PoseDetector.shared()
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(fps / hz)))
    x0, y0, x1, y1 = far_window(cam)
    rows: list = []
    frames: list[np.ndarray] = []
    ids: list[int] = []

    def flush() -> None:
        checkpoint()
        for zoom, dx, dy, imgs in ((0, 0, 0, frames), (1, x0, y0, [f[y0:y1, x0:x1] for f in frames])):
            for i, dets in zip(ids, det.detect(imgs)):
                for d in dets:
                    k = d.kpts + [dx, dy, 0]
                    rows.append(np.r_[i, zoom, d.conf, d.bbox + [dx, dy, dx, dy], k.ravel()])
        frames.clear()
        ids.clear()

    f = 0
    while cap.grab():
        if f % step == 0:
            ok, img = cap.retrieve()
            if ok:
                frames.append(img)
                ids.append(f // step)
                if len(frames) == batch:
                    flush()
                    if progress:
                        progress(f / max(total, 1))
        f += 1
    if frames:
        flush()
    cap.release()
    return Bodies(fps / step, (f + step - 1) // step, np.array(rows, np.float32).reshape(-1, 58))


# ------------------------------------------------------------------ the ball
def _blobs(hm: np.ndarray, win: tuple[int, int, int, int]) -> list[tuple[float, float, float]]:
    n, lab, stats, _ = cv2.connectedComponentsWithStats((hm > LOW).astype(np.uint8))
    sx, sy = (win[2] - win[0]) / IN_W, (win[3] - win[1]) / IN_H
    out = []
    for k in range(1, n):
        x, y, w, h = stats[k, :4]
        sub = hm[y : y + h, x : x + w] * (lab[y : y + h, x : x + w] == k)
        ys, xs = np.mgrid[y : y + h, x : x + w]
        tot = float(sub.sum())
        cx, cy = float((xs * sub).sum()) / tot, float((ys * sub).sum()) / tot
        out.append((win[0] + (cx + 0.5) * sx, win[1] + (cy + 0.5) * sy, float(sub.max())))
    return out


SHRUNK = ((0.5, 0), (1 / 3, 256))  # smaller copies of the whole picture side by side: scale, left edge in the input


def _small(img: np.ndarray) -> np.ndarray:
    """The network knows small balls. By the near glass a padel ball is ten times bigger: shown smaller, it is seen."""
    out = np.full((IN_H, IN_W, 3), (150, 110, 60), np.uint8)
    for k, x in SHRUNK:
        w, h = int(IN_W * k), int(IN_H * k)
        out[:h, x : x + w] = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    return out


def _from_small(blobs: list, cam: Camera) -> list[tuple[float, float, float]]:
    """Blobs of the shrunk copies (in the input's pixels) back in the whole picture."""
    out = []
    for u, v, s in blobs:
        for k, x in SHRUNK:
            if x <= u < x + IN_W * k and v < IN_H * k:
                out.append(((u - x) / (IN_W * k) * cam.width, v / (IN_H * k) * cam.height, s))
    return out


def ball(video: Path, cam: Camera, batch: int = 8, progress=None) -> tuple[np.ndarray, float]:
    """Candidates (m, 4): frame, u, v (pixels), score; and the frames a second. WASB's network, taught on tennis:
    three frames at a time, on the whole picture, on the far zoom and on the picture shrunk."""
    import torch

    from nitobad.device import current
    from nitobad.wasb_net import build

    weights = MODELS_DIR / "wasb-tennis" / "wasb_tennis_best.pth.tar"
    if not weights.exists():
        raise FileNotFoundError("the ball's model is missing: python scripts/download_models.py")
    device = current().spec
    net = build()
    state = torch.load(weights, map_location="cpu", weights_only=False)
    net.load_state_dict(state.get("model_state_dict", state))
    net.eval().to(device)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    wins = [(0, 0, cam.width, cam.height), far_window(cam), None]
    out: list = []
    pending: list = []

    def prep(img: np.ndarray, win) -> np.ndarray:
        if win is None:
            crop = _small(img)
        else:
            crop = cv2.resize(img[win[1] : win[3], win[0] : win[2]], (IN_W, IN_H), interpolation=cv2.INTER_AREA)
        return ((cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)

    def flush() -> None:
        checkpoint()
        x = np.stack([np.concatenate([fr[1][w] for fr in tri], 0) for tri in pending for w in range(3)])
        with torch.no_grad():
            hms = net(torch.from_numpy(x).to(device))[0].float().sigmoid().cpu().numpy()
        for k, tri in enumerate(pending):
            for j, (f, _) in enumerate(tri):
                got = [(b, 12) for w in (1, 0) for b in _blobs(hms[3 * k + w][j], wins[w])]
                got += [(b, 25) for b in _from_small(_blobs(hms[3 * k + 2][j], (0, 0, IN_W, IN_H)), cam)]
                kept: list = []
                for (u, v, s), apart in got:
                    if all(np.hypot(u - a, v - b) > apart for a, b, _ in kept):
                        kept.append((u, v, s))
                out.extend((f, *b) for b in kept)
        pending.clear()

    f, tri = 0, []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        tri.append((f, [prep(img, w) for w in wins]))
        if len(tri) == 3:
            pending.append(tri)
            tri = []
            if len(pending) == batch:
                flush()
                if progress:
                    progress(f / max(total, 1))
        f += 1
    if pending:
        flush()
    cap.release()
    return np.array(out, np.float32).reshape(-1, 4), float(fps)


# ------------------------------------------------------------------ the net
NET_CELL = 0.35  # metres of net in each column of `net_moves`
NET_X = np.arange(0.3, 9.71, 0.05)


def net_moves(video: Path, cam: Camera) -> np.ndarray:
    """How much each part of the net's mesh changes from a picture to the next (n, columns): 0 at rest, about 20 when
    a ball has just hit it."""
    z = np.linspace(0.12, 0.80, 15)
    uv = cam.project(np.array([[a, NET_Y, b] for b in z for a in NET_X])).reshape(len(z), len(NET_X), 2)
    uv = uv.astype(np.float32)
    top, low = int(uv[..., 1].min()) - 2, int(uv[..., 1].max()) + 3
    per = int(round(NET_CELL / 0.05))
    cols = len(NET_X) // per
    cap = cv2.VideoCapture(str(video))
    out, last = [], None
    while True:
        ok, img = cap.read()
        if not ok:
            break
        grey = cv2.cvtColor(img[top:low], cv2.COLOR_BGR2GRAY)
        now = cv2.remap(grey, uv[..., 0], uv[..., 1] - top, cv2.INTER_LINEAR).astype(np.float32)
        d = np.zeros_like(now) if last is None else np.minimum(np.abs(now - last), 40)
        out.append(d.mean(0)[: cols * per].reshape(cols, per).mean(1))
        last = now
        if len(out) % 250 == 0:
            checkpoint()
    cap.release()
    return np.array(out, np.float32).reshape(-1, cols)
