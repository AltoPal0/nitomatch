"""The two pairs, sample by sample. Who is who does not matter here: friends rotate partners between sets, and the
tactics are a pair's. So a slot is only "one of the two players of this end", followed from sample to sample.

The camera is on top of the near glass and does not see the floor under it, nor the two near corners. A player whose
feet are out of the picture is placed from the rest of the body (detect.from_body); one who vanishes altogether is in
the part of the cage the camera does not see, as near as possible to where they were lost, and marked `guessed`.
A padel court is a cage: nobody is put outside its walls, but by the doors at the net.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .court import LENGTH, NET_Y, WIDTH, Camera
from .detect import People

BODY = 0.3  # a standing player's middle is at least this far from the walls, metres
DOOR = 2.0  # the doors are this close to the net at most
HEAD_Z = 1.6
DEEP_FROM = 4.6  # last seen this close to the near glass (or never seen): gone under the camera
FILL_S = 1.2  # a player lost elsewhere is drawn between two sights this far apart
SPEED = 7.0  # m/s, a sprint


@dataclass
class Pairs:
    hz: float
    xy: np.ndarray  # (2 ends, 2 slots, n, 2) court metres, NaN when unknown
    guessed: np.ndarray  # (2, 2, n) out of the picture: in the blind part of the cage, the exact place unknown

    @property
    def n(self) -> int:
        return self.xy.shape[2]

    def from_net(self) -> np.ndarray:
        """(2, 2, n) metres from the net."""
        return np.abs(self.xy[..., 1] - NET_Y)


def _two(d: np.ndarray, end: int) -> np.ndarray:
    """The rows of the two likeliest players of an end among the people of a sample."""
    d = d[(d[:, 2] < NET_Y) if end == 0 else (d[:, 2] >= NET_Y)]
    if len(d) <= 2:
        return d
    out = np.maximum(0, np.maximum(-d[:, 1], d[:, 1] - WIDTH))
    return d[np.argsort(-(d[:, 3] - out))[:2]]


def pairs(p: People, cam: Camera | None = None) -> Pairs:
    n, hz = p.n, p.hz
    blind = _blind(cam)
    xy = np.full((2, 2, n, 2), np.nan)
    by = [p.rows[p.rows[:, 0] == i] for i in range(n)]
    for end in (0, 1):
        last = [None, None]  # (sample, xy)
        for i in range(n):
            d = _two(by[i], end)[:, 1:3]
            if not len(d):
                continue

            def cost(s: int, q: np.ndarray) -> float:
                if last[s] is None:
                    return 3.0
                k, at = last[s]
                return max(0.0, float(np.hypot(*(q - at))) - 0.5 * SPEED * min((i - k) / hz, 1.5))

            if len(d) == 2:
                straight, crossed = cost(0, d[0]) + cost(1, d[1]), cost(0, d[1]) + cost(1, d[0])
                plan = [(0, 0), (1, 1)] if straight <= crossed else [(0, 1), (1, 0)]
            else:
                plan = [(int(cost(1, d[0]) < cost(0, d[0])), 0)]
            for s, k in plan:
                xy[end, s, i] = d[k]
                last[s] = (i, d[k].astype(float))
    guessed = np.zeros((2, 2, n), bool)
    for end in (0, 1):
        for s in (0, 1):
            _fill(xy[end, s], guessed[end, s], hz, blind if end == 0 else None)
    # a light smoothing: the feet jitter by a few pixels, half a metre at the far end
    k = np.array([0.25, 0.5, 0.25])
    for a in xy.reshape(4, n, 2):
        ok = np.isfinite(a[:, 0])
        w = np.convolve(ok, k, "same")
        sm = np.stack([np.convolve(np.where(ok, a[:, c], 0), k, "same") / np.maximum(w, 1e-9) for c in (0, 1)], 1)
        a[ok] = sm[ok]
    _in_the_cage(xy)
    return Pairs(hz, xy, guessed)


def _in_the_cage(xy: np.ndarray) -> None:
    x, y = xy[..., 0], xy[..., 1]
    with np.errstate(invalid="ignore"):
        door = np.abs(y - NET_Y) < DOOR
    x[~door] = np.clip(x[~door], BODY, WIDTH - BODY)
    y[:] = np.clip(y, BODY, LENGTH - BODY)


def _blind(cam: Camera | None) -> tuple[np.ndarray, np.ndarray]:
    """For x across the court, how far from the near glass a player's head is still out of the picture."""
    xs, ys = np.linspace(BODY, WIDTH - BODY, 48), np.arange(BODY, 5.0, 0.05)
    if cam is None:
        return xs, np.full(len(xs), 1.2)
    g = np.array([[x, y, HEAD_Z] for x in xs for y in ys])
    uv = cam.project(g)
    out = ~((uv[:, 0] > 0) & (uv[:, 0] < cam.width) & (uv[:, 1] > 0) & (uv[:, 1] < cam.height))
    out = out.reshape(len(xs), len(ys))
    first = np.where(out.all(1), len(ys) - 1, (~out).argmax(1))
    return xs, np.maximum(ys[first] - 0.1, BODY)


def _fill(a: np.ndarray, guessed: np.ndarray, hz: float, blind: tuple | None) -> None:
    n = len(a)
    seen = np.flatnonzero(np.isfinite(a[:, 0]))
    edges = [(-1, seen[0])] if len(seen) else [(-1, n)]
    edges += list(zip(seen[:-1], seen[1:])) + ([(seen[-1], n)] if len(seen) else [])
    for i, j in edges:
        if j - i <= 1:
            continue
        gap = slice(i + 1, j)
        before, after = (a[i].copy() if i >= 0 else None), (a[j].copy() if j < n else None)
        ys = [q[1] for q in (before, after) if q is not None]
        if blind is not None and (not ys or min(ys) < DEEP_FROM) and (j - i) / hz > 0.35:
            ends = [q for q in (before, after) if q is not None] or [np.array([WIDTH / 2, 1.2])]
            at = np.linspace(ends[0], ends[-1], j - i - 1)
            a[gap, 0] = at[:, 0]
            a[gap, 1] = np.minimum(at[:, 1], np.interp(at[:, 0], *blind))
            guessed[gap] = True
        elif before is not None and after is not None and (j - i) / hz <= FILL_S:
            t = np.linspace(0, 1, j - i + 1)[1:-1, None]
            a[gap] = before + t * (after - before)
