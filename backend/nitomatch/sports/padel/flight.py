"""Where the ball is over the court, from one camera.

A picture gives a direction, not a distance. But between two touches a ball falls freely, and gravity is known: only
one flight in the court's metres draws the curve seen. So the points are linked into tracks and the tracks cut into
flights. Then the rally is read as a player reads it. After each flight the ball is let go on by itself, bouncing on
the floor and the glass, out of the picture too: under the camera, over the top. The next flight must be that same
ball come back, or one sent by a player who could reach it. A ball of the next court explains nothing and is left
out. What is worked out rather than seen is marked so.

The players are the umpires: if they play on, the ball was good. So before a hit it came down on the hitter's side once
at most, and on the floor before any glass or fence. A way unseen is then worked out again from both of its ends: the
place where it was lost and the place where it was hit. A ball stopped by the net makes the net shake, and falls.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .court import LENGTH, NET_Y, WIDTH, Camera
from .players import Pairs

G = np.array([0.0, 0.0, -9.81])
DRAG = 0.019  # 1/m, a padel ball's: 0.5 * air * Cd * area / mass
NOISE_PX = 2.0  # of a ball's centre as detected, far away
NOISE_NEAR = 14.0  # and more by this over its distance in metres: a big ball's centre is less sure
MISS = 9.0  # squared error, in noises, past which a point is not this ball's
NEW_FLIGHT = 14.0  # what one more flight costs in a track, same unit
MIN_POINTS = 4
FAST_PX = 190.0  # a picture: a ball flying by the camera
GAP_FRAMES = 3  # a track goes on over this many unseen pictures
STILL_PX, STILL_S = 12, 10  # see rallies.py
ROOM = (np.array([-0.8, -0.8, -0.6]), np.array([WIDTH + 0.8, LENGTH + 0.8, 11.0]))
FASTEST = 45.0  # m/s
RADIUS = 0.033


MIN_FIT = 1.5  # squared error a point, in noises, over which a flight fits nowhere in this cage
DEPTHS = np.geomspace(1.2, 24.0, 44)  # metres along the line of sight where a flight may begin
PLACES = 14  # how many of them are kept for a flight
# a padel ball's bounces: what is left of the speed across the surface and along it
FLOOR, GLASS = (0.74, 0.80), (0.70, 0.88)
GLASS_H, SIDE_H = 4.0, 3.0  # the walls at the ends and along the sides
NET_H = 0.88
AHEAD_S, STEP_S = 4.0, 0.02  # the ball is followed on its own this long
BEFORE_S = 1.8  # and back from where it comes back into sight
REACH, HIGH = 1.1, 3.3  # what a player can hit, metres
SOUND, HEARD_S = 340.0, 0.07
# costs, against the points explained: a hit, a touch of the floor or the glass, no explanation
HIT, TOUCH, BREAK = 3.0, 0.7, 15.0
WORTH, MOST = 1.0, 12.0  # of a point seen, of a whole flight
WRONG = 8.0  # a hit after the ball was out, or by the pair that had hit it already
OWN_GLASS = 3.0  # what a shot off one's own glass costs
HARDEST = 32.0  # m/s, how fast it may be sent there
THROUGH = 8.0  # a flight seen going through the net
NET_SHAKES, NET_MAY = 16.0, 9.0  # see net_hits: the net was hit for sure, or maybe
NET_STIRS = 6.0  # less than that: only when the ball is then seen rolling away from there
ROLL_S, ROLL_M, ROLL_SPEED = 1.3, 2.0, 3.0  # how soon, how near the net and how slowly (m/s)
IN_NET = 6.0  # what a flight that ends in a net seen shaking explains more than another
# other speeds a ball may have had when it was lost: along the line of sight, across, up (m/s), and their cost
OTHERWISE = np.array([[0, 0, 0], [1.6, 0, 0], [-1.6, 0, 0], [0, 0.8, 0], [0, -0.8, 0], [0, 0, 0.8], [0, 0, -0.8]])
UNLIKE = 0.5
LOOSE = (
    1.4,
    0.08,
    0.08,
)  # how far the speed of a ball let go may be from the one seen: m/s, share of it, more a bounce
LONG_S = 0.3  # unseen for longer than this, they are tried


@dataclass
class Flight:
    f: np.ndarray  # frames
    uv: np.ndarray
    track: int = 0
    # the places in the cage that explain it: position and speed at both ends, constant acceleration, cost
    p0: np.ndarray | None = None
    v0: np.ndarray | None = None
    acc: np.ndarray | None = None
    p1: np.ndarray | None = None
    v1: np.ndarray | None = None
    cost: np.ndarray | None = None
    net: float | None = None  # when the net stopped it, seconds
    # had it come off the glass of the pair that hit it, see off_own_glass: how long before, its speed then, what it costs
    glass: np.ndarray | None = None
    v_glass: np.ndarray | None = None
    c_glass: np.ndarray | None = None


@dataclass
class Touch:
    t: float  # seconds
    kind: str  # "floor", "glass", "net" or "hit"
    p: np.ndarray
    seen: bool = True
    slot: tuple[int, int] | None = None
    sure: bool = True  # False: guessed after the ball was lost


@dataclass
class Ball:
    """The ball of a rally, picture by picture."""

    f: np.ndarray  # frames, one by one
    p: np.ndarray  # (n, 3) metres, NaN when unknown
    seen: np.ndarray  # (n,) seen, or worked out
    touches: list[Touch]
    breaks: int = 0  # times the ball was lost without an explanation
    used: list = None  # the flights kept
    lost: list = None  # when, seconds: the first picture after each of the breaks

    def between(self, t0: float, t1: float, fps: float) -> Ball:
        ok = (self.f >= t0 * fps) & (self.f <= t1 * fps)
        lost = [t for t in self.lost if t0 <= t <= t1]
        touches = [k for k in self.touches if t0 <= k.t <= t1]
        return Ball(self.f[ok], self.p[ok], self.seen[ok], touches, len(lost), self.used, lost)


# ------------------------------------------------------------------ pictures -> tracks
def _moving(c: np.ndarray, fps: float) -> np.ndarray:
    cell = (c[:, 1:3] // STILL_PX).astype(int)
    when: dict[tuple[int, int], set] = {}
    for (i, j), f in zip(cell, c[:, 0]):
        when.setdefault((i, j), set()).add(int(f / fps))
    near = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]
    n = [len(set().union(*(when.get((i + a, j + b), ()) for a, b in near))) for i, j in cell]
    return c[np.array(n, int) < STILL_S] if len(c) else c


def tracks(c: np.ndarray, fps: float) -> list[np.ndarray]:
    """Chains (k, 3) of frame, u, v going on at about the same speed from picture to picture."""
    c = _moving(c, fps)
    live: list[list] = []
    done: list[list] = []
    for f in np.unique(c[:, 0]):
        now = c[c[:, 0] == f]
        keep = []
        for t in live:
            (keep if f - t[-1][0] <= GAP_FRAMES else done).append(t)
        live = keep
        pick = []
        for i, t in enumerate(live):
            dt = f - t[-1][0]
            last = np.array(t[-1][1:])
            if len(t) > 1:
                v = (last - t[-2][1:]) / (t[-1][0] - t[-2][0])
                guess, gate = last + v * dt, 12 + 0.45 * np.linalg.norm(v) * dt
            else:
                guess, gate = last, 75.0 * dt
            d = np.linalg.norm(now[:, 1:3] - guess, axis=1)
            pick += [(d[j] / gate - 0.05 * min(len(t), 10), i, j) for j in np.flatnonzero(d < gate)]
        used_t, used_c = set(), set()
        for _, i, j in sorted(pick):
            if i not in used_t and j not in used_c:
                live[i].append((float(f), *now[j, 1:3].astype(float)))
                used_t.add(i)
                used_c.add(j)
        # what is left may be a ball near the camera, that goes far from a picture to the next
        pick = []
        for i, t in enumerate(live):
            if len(t) == 1 and i not in used_t:
                d = np.hypot(now[:, 1] - t[0][1], now[:, 2] - t[0][2])
                pick += [(d[j], i, j) for j in np.flatnonzero(d < FAST_PX * (f - t[0][0])) if j not in used_c]
        for _, i, j in sorted(pick):
            if i not in used_t and j not in used_c:
                live[i].append((float(f), *now[j, 1:3].astype(float)))
                used_t.add(i)
                used_c.add(j)
        live += [[(float(f), *now[j, 1:3].astype(float))] for j in range(len(now)) if j not in used_c]
    return [np.array(t) for t in done + live if len(t) >= MIN_POINTS]


# ------------------------------------------------------------------ tracks -> flights
def _planes(cam: Camera, uv: np.ndarray) -> tuple[np.ndarray, float]:
    """(n, 2, 3): two directions across each line of sight, and pixels per radian near the middle."""
    d = cam.rays(uv)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    a = np.cross(d, [0.0, 0.0, 1.0])
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    return np.stack([a, np.cross(d, a)], 1), cam.focal * cam._half


def _solve(cam: Camera, e: np.ndarray, px: float, t: np.ndarray, start: np.ndarray | None = None):
    """One free flight through lines of sight: position and speed at t[0], and what each point's error costs."""
    tt = t - t[0]
    acc, dist, w = G.copy(), np.full(len(t), 9.0), np.ones(len(t))
    prior_w = np.r_[1 / np.array([5, 8, 3.0]), 1 / np.array([12, 18, 9.0])]
    prior = np.r_[WIDTH / 2, NET_Y, 1.5, 0, 0, 0]
    if start is not None:
        prior, prior_w = np.r_[start, 0, 0, 0], np.r_[25.0, 25.0, 25.0, prior_w[3:] / 2]
        dist = np.full(len(t), max(1.0, float(np.linalg.norm(start - cam.centre))))
    for turn in range(4):
        noise = np.hypot(NOISE_PX, NOISE_NEAR / dist)
        k = (px / noise / dist * np.sqrt(w))[:, None, None]
        a = np.concatenate([e * k, e * k * tt[:, None, None]], 2).reshape(-1, 6)
        b = (np.einsum("nij,nj->ni", e, cam.centre - 0.5 * acc * (tt**2)[:, None]) * k[:, :, 0]).ravel()
        x = np.linalg.lstsq(np.r_[a, np.diag(prior_w)], np.r_[b, prior * prior_w], rcond=None)[0]
        p = x[:3] + x[3:] * tt[:, None] + 0.5 * acc * (tt**2)[:, None]
        dist = np.maximum(np.linalg.norm(p - cam.centre, axis=1), 1.0)
        r = np.linalg.norm(np.einsum("nij,nj->ni", e, p - cam.centre), axis=1) / dist * px / noise
        w = 1 / (1 + (r / 2.5) ** 2)
        mid = x[3:] + acc * tt[-1] / 2
        acc = G - DRAG * np.linalg.norm(mid) * mid if np.linalg.norm(mid) < FASTEST else G.copy()
    return x[:3], x[3:], acc, np.minimum(r**2, MISS) + 2 * np.log(noise / NOISE_PX)


def flights(cam: Camera, tr: np.ndarray, fps: float, no: int = 0) -> list[Flight]:
    """The fewest free flights that explain a track."""
    n = len(tr)
    e, px = _planes(cam, tr[:, 1:3])
    t = tr[:, 0] / fps
    best = np.full(n + 1, np.inf)
    best[0] = 0
    back: list = [None] * (n + 1)
    for b in range(1, n + 1):
        # a point left alone
        if best[b - 1] + MISS < best[b]:
            best[b], back[b] = best[b - 1] + MISS, (b - 1, None)
        for a in range(max(0, b - 60), b - MIN_POINTS + 1):
            if best[a] + NEW_FLIGHT >= best[b]:
                continue
            got = _solve(cam, e[a:b], px, t[a:b])
            cost = best[a] + NEW_FLIGHT + got[3].sum()
            if cost < best[b]:
                best[b], back[b] = cost, (a, got)
    out, b = [], n
    while b > 0:
        a, got = back[b]
        if got is not None:
            out.append(Flight(tr[a:b, 0], tr[a:b, 1:3], no))
        b = a
    return out[::-1]


def _inside(p: np.ndarray) -> np.ndarray:
    return ((p >= ROOM[0]) & (p <= ROOM[1])).all(-1)


def _bounced(p: np.ndarray, v: np.ndarray, acc: np.ndarray, s: float) -> np.ndarray:
    """Where a flight is that long after, with one bounce on the floor if it comes down before."""
    free = p + v * s + 0.5 * acc * s * s
    if free[2] >= 0 or p[2] <= 0:
        return free
    down = (-v[2] - np.sqrt(v[2] ** 2 - 2 * acc[2] * p[2])) / acc[2]
    at, fast, left = p + v * down + 0.5 * acc * down**2, v + acc * down, s - down
    return at + fast * [FLOOR[1], FLOOR[1], -FLOOR[0]] * left + 0.5 * G * left**2


def in_cage(cam: Camera, q: Flight, fps: float) -> bool:
    """The places inside this cage where the flight may be; False when it fits nowhere. When the net stopped it, it must
    be there at that time."""
    e, px = _planes(cam, q.uv)
    t = q.f / fps
    d = cam.rays(q.uv[:1])[0]
    d /= np.linalg.norm(d)
    span = t[-1] - t[0]

    def at(depth: float) -> tuple | None:
        start = cam.centre + depth * d
        if not _inside(start):
            return None
        p0, v0, acc, r = _solve(cam, e, px, t, start)
        p1, v1 = p0 + v0 * span + 0.5 * acc * span**2, v0 + acc * span
        fast = max(np.linalg.norm(v0), np.linalg.norm(v1))
        if not _inside(p0) or not _inside(p1) or fast > FASTEST or fast < 0.7:
            return None
        cost = r.sum() + (fast / 25.0) ** 2
        if (p0[1] - NET_Y) * (p1[1] - NET_Y) < 0:
            when = (NET_Y - p0[1]) / ((p1[1] - p0[1]) / max(span, 1e-6))
            if p0[2] + v0[2] * when + 0.5 * acc[2] * when**2 < NET_H - 0.08:
                cost += THROUGH
        if q.net is not None:
            s = q.net - t[-1]
            there = _bounced(p1, v1, acc, s)
            cost += ((there[1] - NET_Y) / 0.35) ** 2 + (max(there[2] - NET_H - 0.05, 0) / 0.12) ** 2
            cost += (max(-there[2], 0) / 0.12) ** 2
        return cost, p0, v0, acc, p1, v1

    tried = [(s, at(s)) for s in (DEPTHS if q.net is None else np.geomspace(DEPTHS[0], DEPTHS[-1], 170))]
    got = [g for _, g in tried if g is not None]
    if not got:
        return False
    low = min(g[0] for g in got)
    if low > MIN_FIT * len(t) + 6 + (2 if q.net is not None else 0):
        return False
    # where it would begin or end right on the floor or on the glass of an end
    exact = []
    for (s0, a), (s1, b) in zip(tried[:-1], tried[1:]):
        if a is None or b is None or min(a[0], b[0]) > low + 12:
            continue
        for end in (1, 4):
            for ax, val in ((2, 0.15), (1, 0.15), (1, LENGTH - 0.15)):
                u, w = a[end][ax] - val, b[end][ax] - val
                if u * w < 0:
                    exact.append(at(s0 + (s1 - s0) * u / (u - w)))
    exact = [g for g in exact if g is not None and g[0] < low + 9]
    got = [g for g in got if g[0] < low + 9]
    if len(got) > PLACES:
        got = [got[i] for i in np.unique(np.linspace(0, len(got) - 1, PLACES).round().astype(int))]
    got += exact
    q.cost, q.p0, q.v0, q.acc, q.p1, q.v1 = (np.array([g[k] for g in got]) for k in range(6))
    q.cost = q.cost - low
    return True


# ------------------------------------------------------------------ the ball left to itself
def let_go(
    p: np.ndarray, v: np.ndarray, seconds: float = AHEAD_S, net_at: float | None = None, still: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Balls (n, 3) with their speeds, on their own in the cage, bounces included. Every STEP_S: places (n, k, 3),
    speeds (n, k, 3) and touches so far (n, k, 3) of the floor, of the walls and of the net. `net_at`: the net is known
    to stop them that long after. `still`: it is known not to have moved, so they went over it."""
    p, v = p.astype(float).copy(), v.astype(float).copy()
    n, k = len(p), int(round(seconds / STEP_S)) + 1
    P, V, N = np.empty((n, k, 3)), np.empty((n, k, 3)), np.zeros((n, k, 3), int)
    count, gone = np.zeros((n, 3), int), np.zeros(n, bool)  # gone: over the walls
    for i in range(k):
        P[:, i], V[:, i], N[:, i] = p, v, count
        was = p[:, 1].copy()
        acc = G - DRAG * np.linalg.norm(v, axis=1, keepdims=True) * v
        p = p + v * STEP_S + 0.5 * acc * STEP_S**2
        v = v + acc * STEP_S
        # the net stops what goes through it
        net = ((was - NET_Y) * (p[:, 1] - NET_Y) < 0) & (p[:, 2] < NET_H)
        if net_at is not None:
            net = np.full(n, i == max(0, int(round(net_at / STEP_S))))
        elif still:
            p[net, 2], v[net, 2] = NET_H + 0.05, np.maximum(v[net, 2], 0)
            net[:] = False
        side = np.where(count[:, 2] > 0, np.sign(was - NET_Y), -np.sign(v[:, 1]))
        p[net, 1] = NET_Y + 0.12 * side[net]
        p[net, 2] = np.minimum(p[net, 2], NET_H)
        v[net] = np.c_[0.1 * v[net, 0], 0.3 * side[net], np.minimum(0.2 * v[net, 2], 0)]
        count[net, 2] += 1
        low = (p[:, 2] < RADIUS) & (v[:, 2] < 0)
        p[low, 2] = 2 * RADIUS - p[low, 2]
        v[low] *= [FLOOR[1], FLOOR[1], -FLOOR[0]]
        count[low, 0] += 1
        for ax, size, high in ((0, WIDTH, SIDE_H), (1, LENGTH, GLASS_H)):
            for at, sign in ((RADIUS, -1), (size - RADIUS, 1)):
                past = ((p[:, ax] - at) * sign > 0) & (v[:, ax] * sign > 0) & ~gone
                hit = past & (p[:, 2] < high)
                gone |= past & ~hit
                p[hit, ax] = 2 * at - p[hit, ax]
                keep = np.full(3, GLASS[1])
                keep[ax] = -GLASS[0]
                v[hit] *= keep
                count[hit, 1] += 1
    return P, V, N


# What the rules say of a ball: 2 * (pair that hit it) + (has it come down on the other side), or
OUT, FREE = 4, 5  # the point is over, or nothing is known


def rules(P: np.ndarray, N: np.ndarray) -> np.ndarray:
    """(n, k, 6): the state of each ball at each step, for each state it may start in."""
    n, k = P.shape[:2]
    out = np.empty((n, k, 6), int)
    now = np.tile(np.arange(6), (n, 1))
    out[:, 0] = now
    new = np.diff(N, axis=1) > 0
    side = (P[..., 1] > NET_Y).astype(int)
    for i in range(1, k):
        if new[:, i - 1].any():
            by, down, playing = now // 2, now % 2, now < OUT
            other = side[:, i, None] != by
            floor, wall, net = (new[:, i - 1, c, None] for c in range(3))
            over = playing & ((floor & (~other | (down == 1))) | (wall & other & (down == 0)))
            over |= playing & net & (N[:, i, 2, None] > 0)
            now = np.where(playing & floor & other & (down == 0), now + 1, now)
            now = np.where(over, OUT, now)
        out[:, i] = now
    return out


@dataclass
class _Ahead:
    """What becomes of each place of a flight, and of the other speeds it may have had."""

    P: np.ndarray
    V: np.ndarray
    N: np.ndarray
    S: np.ndarray  # see rules
    of: np.ndarray  # the place each comes from
    cost: np.ndarray


def _ahead(q: Flight, fps: float, cam: Camera, wide: bool, still: bool) -> _Ahead:
    n = len(q.cost)
    how = OTHERWISE if wide and q.net is None else OTHERWISE[:1]
    see = q.p1 - cam.centre
    see /= np.linalg.norm(see, axis=1, keepdims=True)
    side = np.cross(see, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    v = np.concatenate([q.v1 + a * see + b * side + [0, 0, c] for a, b, c in how])
    net_at = None if q.net is None else q.net - q.f[-1] / fps
    P, V, N = let_go(np.tile(q.p1, (len(how), 1)), v, AHEAD_S, net_at, still)
    cost = np.repeat(np.where(np.abs(how).sum(1) > 0, UNLIKE, 0.0), n)
    return _Ahead(P, V, N, rules(P, N), np.tile(np.arange(n), len(how)), cost)


@dataclass
class _Link:
    alone: np.ndarray  # (balls of a, places of b): what it costs to be the same ball, left to itself
    m: int  # steps between them
    hit: np.ndarray  # (balls of a, places of b, 2 pairs, good or out): the same with a hit in between
    at: np.ndarray  # step of the hit
    slot: np.ndarray


def off_own_glass(b: Flight, thuds: np.ndarray, fps: float, cam: Camera) -> None:
    """A shot sent hard at one's own glass goes back over the net. For each place of a flight: when it left that glass
    if it did. Only at the camera's end, where the glass is under the microphone and has to be heard (`thuds`): without
    it any shot could have been such a one. That time is surer than the speed of a ball seen for a few pictures only, so
    the speed gives way."""
    n = len(b.cost)
    b.glass, b.v_glass, b.c_glass = np.full(n, np.inf), b.v0.copy(), np.full(n, np.inf)
    up = b.v0[:, 1] > 0
    wall = np.where(up, RADIUS, LENGTH - RADIUS)
    for x in thuds:
        s = b.f[0] / fps - x + np.abs(wall - cam.centre[1]) / SOUND
        ok = (np.abs(wall - cam.centre[1]) < NET_Y) & (s > 2 * STEP_S) & (s < BEFORE_S)
        s = np.where(ok, s, 1.0)
        v0 = b.v0.copy()
        v0[:, 1] = (b.p0[:, 1] - wall) / s + 0.5 * b.acc[:, 1] * s
        w, v = b.p0 - v0 * s[:, None] + 0.5 * b.acc * s[:, None] ** 2, v0 - b.acc * s[:, None]
        v = v / [GLASS[1], -GLASS[0], GLASS[1]]
        ok &= (w[:, 2] > RADIUS) & (w[:, 2] < GLASS_H) & (w[:, 0] > 0) & (w[:, 0] < WIDTH)
        ok &= ((v0[:, 1] > 0) == up) & ((v[:, 1] < 0) == up) & (np.linalg.norm(v, axis=1) < HARDEST)
        loose = LOOSE[0] + LOOSE[1] * np.linalg.norm(b.v0, axis=1)
        c = np.where(ok, ((v0 - b.v0)[:, 1] / loose) ** 2, np.inf)
        new = c < b.c_glass
        b.glass[new], b.v_glass[new], b.c_glass[new] = s[new], v0[new], c[new]


def _came(b: Flight, back: np.ndarray) -> np.ndarray:
    """Where a ball was that long before it is first seen: (places, times, 3), after a hit. Straight, or off the glass
    behind the player when it was hit before it left that glass."""
    back = back[None, :, None]
    p = b.p0[:, None] - b.v0[:, None] * back + 0.5 * b.acc[:, None] * back**2
    if b.glass is None or not np.isfinite(b.glass).any():
        return p
    s = np.where(np.isfinite(b.glass), b.glass, 0)[:, None]
    w = b.p0 - b.v_glass * s + 0.5 * b.acc * s * s
    v = (b.v_glass - b.acc * s) / [GLASS[1], -GLASS[0], GLASS[1]]
    r = back - s[:, None]
    return np.where(back > b.glass[:, None, None], w[:, None] - v[:, None] * r + 0.5 * G * r * r, p)


def _link(a: Flight, b: Flight, h: _Ahead, fps: float, pr: Pairs, cam: Camera, heard: np.ndarray) -> _Link:
    P, V, N = h.P, h.V, h.N
    gap = (b.f[0] - a.f[-1]) / fps
    m = min(int(round(gap / STEP_S)), P.shape[1] - 1)
    # the same ball, left to itself
    n = N[:, m, :2].sum(1)
    dp = np.linalg.norm(P[:, m][:, None] - b.p0[None], axis=2)
    dv = np.linalg.norm(V[:, m][:, None] - b.v0[None], axis=2)
    sp = 0.4 + gap * (0.35 + 0.45 * np.minimum(n, 3))[:, None]
    sv = LOOSE[0] + (LOOSE[1] + LOOSE[2] * np.minimum(n, 3))[:, None] * np.linalg.norm(V[:, m], axis=1)[:, None]
    alone = (dp / sp) ** 2 + (dv / sv) ** 2 + TOUCH * n[:, None] + 6.0 * (N[:, m, 0] > 1)[:, None] + h.cost[:, None]
    # a player in between
    steps = np.arange(0, m + 1, 1 if m <= 15 else 2)
    back = gap - steps * STEP_S
    ok = back <= BEFORE_S
    steps, back = steps[ok], back[ok]
    pa = P[:, steps]
    pb = _came(b, back)
    off_glass = back[None] > b.glass[:, None]  # (places, steps)
    off = ((pa[:, None] - pb[None]) ** 2).sum(3) / (0.5 + 0.35 * gap) ** 2
    # where it was hit: the way back from what is seen next is the shorter one, trust it more
    w = np.clip(steps * STEP_S / max(gap, 1e-6), 0.5, 1.0)[:, None]
    mid = pa[:, None] * (1 - w) + pb[None] * w
    when = a.f[-1] / fps + steps * STEP_S
    i = np.clip((when * pr.hz).round().astype(int), 0, pr.n - 1)
    high = np.maximum(mid[..., 2] - HIGH, 0) + np.maximum(-mid[..., 2], 0)
    c = HIT + off + (high / 0.3) ** 2
    if len(heard):
        way = np.linalg.norm(mid - cam.centre, axis=-1) / SOUND
        near = heard[(heard > when[0] - 0.2) & (heard < when[-1] + 0.3)]
        late = np.full(off.shape, 9.0)
        for x in near:
            late = np.minimum(late, np.abs(when + way - x))
        c = c + 2.0 * ((late > HEARD_S) & ~off_glass[None])  # off the glass: the glass is what is heard
    c = c + np.where(off_glass, OWN_GLASS + np.where(off_glass, b.c_glass[:, None], 0), 0)[None]
    c = c + (TOUCH * N[:, steps, :2].sum(2) + h.cost[:, None])[:, None]
    shape = (len(P), len(b.cost), 2, 2)
    hit, at, slot = np.full(shape, np.inf), np.zeros(shape, int), np.zeros(shape, int)
    for end in (0, 1):
        away = (b.v0[:, 1] * (1 if end == 0 else -1) > 0)[None, :, None]
        far = np.full((2, *off.shape), np.inf)
        for k in (0, 1):
            q = pr.xy[end, k, i]
            d = np.maximum(np.hypot(mid[..., 0] - q[:, 0], mid[..., 1] - q[:, 1]) - REACH, 0)
            d = (d / np.where(pr.guessed[end, k, i], 1.0, 0.45)) ** 2
            far[k] = np.where(np.isfinite(d), d, np.inf)
        x = c + far.min(0) + np.where(away, 0.0, 5.0)
        by = far.argmin(0)
        # hit while still good, whoever of the other pair had sent it; or whatever happened
        good = h.S[:, steps][:, :, [2 * (1 - end), 2 * (1 - end) + 1]]
        for g in (0, 1):
            # g: had it come down already when it was lost
            y = x + WRONG * (good[:, None, :, g] == OUT)
            j = y.argmin(2)
            hit[:, :, end, g] = np.take_along_axis(y, j[..., None], 2)[..., 0]
            at[:, :, end, g] = steps[j]
            slot[:, :, end, g] = np.take_along_axis(by, j[..., None], 2)[..., 0]
    return _Link(alone, m, hit, at, slot)


@dataclass
class _Step:
    """How the ball came to a flight."""

    i: int  # the flight before
    x: int  # its place
    z: int  # and the ball let go from there
    state: int
    kind: str  # "alone", "hit" or "break"
    at: int = 0
    who: tuple[int, int] = (0, 0)


def read(
    fs: list[Flight],
    fps: float,
    cam: Camera,
    pr: Pairs,
    heard: np.ndarray,
    t0: float,
    t1: float,
    still: bool = False,
    thuds: np.ndarray | None = None,
) -> Ball:
    """The best story of a rally: which flights are the ball's, where, and what happened in between. `still`: the net
    does not move but in the flights that say so."""
    f = np.arange(int(t0 * fps), int(t1 * fps) + 1)
    out = Ball(f, np.full((len(f), 3), np.nan), np.zeros(len(f), bool), [], 0, [], [])
    fs = sorted(fs, key=lambda q: q.f[0])
    if not fs:
        return out
    for q in fs:
        off_own_glass(q, np.zeros(0) if thuds is None else thuds, fps, cam)
    near = [_ahead(q, fps, cam, False, still) for q in fs]
    wide: dict[int, _Ahead] = {}
    own = [min(WORTH * len(q.f), MOST) + (IN_NET if q.net is not None else 0) - 0.5 * q.cost for q in fs]
    score = [np.where(np.arange(6) == FREE, o[:, None], -np.inf) for o in own]  # (places, states)
    back: list = [[[None] * 6 for _ in q.cost] for q in fs]
    top = [o.max() for o in own]

    def better(j: int, state: int, new: np.ndarray, step) -> None:
        for y in np.flatnonzero(new > score[j][:, state]):
            score[j][y, state] = new[y]
            back[j][y][state] = step(y)

    for j, b in enumerate(fs):
        for i, a in enumerate(fs[:j]):
            gap = (b.f[0] - a.f[-1]) / fps
            if gap <= 0 or top[i] + own[j].max() <= score[j].max(1).min():
                continue
            # lost and found again, unexplained
            x, s = np.unravel_index(score[i].argmax(), score[i].shape)
            better(
                j,
                FREE,
                score[i][x, s] - BREAK + own[j],
                lambda y, i=i, x=x, s=s: _Step(i, int(x), int(x), int(s), "break"),
            )
            if gap > AHEAD_S:
                continue
            if gap > LONG_S and i not in wide:
                wide[i] = _ahead(a, fps, cam, True, still)
            h = wide[i] if gap > LONG_S else near[i]
            k = _link(a, b, h, fps, pr, cam, heard)
            before = score[i][h.of]  # (balls, states)
            for s in range(6):
                if not np.isfinite(before[:, s]).any():
                    continue
                end = h.S[:, k.m, s]
                for e in np.unique(end):
                    v = np.where((end == e)[:, None], before[:, s, None] - k.alone, -np.inf)
                    z = v.argmax(0)
                    better(
                        j,
                        int(e),
                        v.max(0) + own[j],
                        lambda y, z=z, s=s, i=i, h=h: _Step(i, int(h.of[z[y]]), int(z[y]), s, "alone"),
                    )
                for end in (0, 1):
                    if s < OUT:
                        c = k.hit[:, :, end, s % 2] + (WRONG if s // 2 == end else 0)
                        g = s % 2
                    else:
                        g = 0
                        c = k.hit[:, :, end, 0] + (WRONG if s == OUT else 0)
                    v = before[:, s, None] - c
                    z = v.argmax(0)
                    better(
                        j,
                        2 * end,
                        v.max(0) + own[j],
                        lambda y, z=z, s=s, i=i, h=h, k=k, end=end, g=g: _Step(
                            i,
                            int(h.of[z[y]]),
                            int(z[y]),
                            s,
                            "hit",
                            int(k.at[z[y], y, end, g]),
                            (end, int(k.slot[z[y], y, end, g])),
                        ),
                    )
        top[j] = score[j].max()
    j = int(np.argmax(top))
    y, s = np.unravel_index(score[j].argmax(), score[j].shape)
    chain = []
    while True:
        step = back[j][y][s]
        chain.append((j, int(y), int(s), step))
        if step is None:
            break
        j, y, s = step.i, step.x, step.state
    _draw(out, fs, chain[::-1], fps, near, wide, still)
    return out


def again(
    p: np.ndarray, v: np.ndarray, seconds: float, to: np.ndarray, state: int, good: bool, still: bool
) -> np.ndarray | None:
    """The speed near `v` that takes a ball from `p` to `to` in that time, bounces included, and by the rules if `good`;
    None when there is none."""
    k = int(round(seconds / STEP_S))
    if k < 3:
        return None

    def ends(vs: np.ndarray):
        P, _, N = let_go(np.tile(p, (len(vs), 1)), vs, seconds + STEP_S, None, still)
        out = rules(P, N)[:, k, state] == OUT if good else np.zeros(len(vs), bool)
        return P[:, k], out, N[:, k]

    rng = np.random.default_rng(0)
    best, low, wide = v, np.inf, np.array([1.8, 2.6, 1.8])
    for _ in range(4):
        vs = np.r_[best[None], v[None], best + rng.normal(0, 1, (300, 3)) * wide]
        at, out, _ = ends(vs)
        cost = (((at - to) / 0.25) ** 2).sum(1) + (((vs - v) / 1.8) ** 2).sum(1) + 1e3 * out
        if cost.min() < low:
            best, low = vs[cost.argmin()], cost.min()
        if low < 1e3:
            wide = wide * 0.5
    if low >= 1e3:
        return None
    for _ in range(5):
        at, out, n = ends(np.r_[best[None], best + 0.02 * np.eye(3)])
        jac = (at[1:] - at[0]).T / 0.02
        if (n != n[0]).any():
            break
        step = np.linalg.lstsq(np.r_[jac, 0.05 * np.eye(3)], np.r_[to - at[0], np.zeros(3)], rcond=None)[0]
        new = best + step * min(1.0, 2.0 / max(np.linalg.norm(step), 1e-9))
        a2, o2, _ = ends(new[None])
        if o2[0] or np.linalg.norm(a2[0] - to) >= np.linalg.norm(at[0] - to):
            break
        best = new
    at, out, _ = ends(best[None])
    return best if not out[0] and np.linalg.norm(at[0] - to) < 0.8 and np.linalg.norm(best - v) < 9 else None


def _put(out: Ball, frames: np.ndarray, p: np.ndarray, seen: bool) -> None:
    i = frames.astype(int) - out.f[0]
    ok = (i >= 0) & (i < len(out.f))
    out.p[i[ok]], out.seen[i[ok]] = p[ok], seen


def _touches(out: Ball, P, N, start: float, upto: int, shift=None, sure: bool = True) -> None:
    for kind, col in (("floor", 0), ("glass", 1), ("net", 2)):
        for k in np.flatnonzero(np.diff(N[: upto + 1, col]) > 0):
            p = P[k + 1] + (0 if shift is None else shift * (k + 1) / max(upto, 1))
            if kind != "net" or N[k + 1, 2] == 1:
                out.touches.append(Touch(start + (k + 1) * STEP_S, kind, p, False, None, sure))


def _way(P: np.ndarray, s: np.ndarray, upto: float, first: np.ndarray, last: np.ndarray) -> np.ndarray:
    """Places on a simulated way at the times `s`, moved by `first` at its start and by `last` at its end."""
    k = np.minimum(s / STEP_S, len(P) - 1)
    lo = np.minimum(k.astype(int), len(P) - 2)
    w = (s / max(upto, 1e-6))[:, None]
    return P[lo] + (k - lo)[:, None] * (P[lo + 1] - P[lo]) + first * (1 - w) + last * w


def _draw(out: Ball, fs, chain, fps: float, near, wide, still: bool) -> None:
    """The story in metres. Neighbouring pieces do not quite meet: each takes half of the way."""
    n = len(chain)
    lead, trail = np.zeros((n, 3)), np.zeros((n, 3))  # what is added at the start and at the end of each flight

    def ahead(step: _Step, gap: float) -> _Ahead:
        return wide[step.i] if gap > LONG_S and step.i in wide else near[step.i]

    for c in range(1, n):
        j, y, _, step = chain[c]
        gap = (fs[j].f[0] - fs[step.i].f[-1]) / fps
        if step.kind == "alone" and gap < 0.15:
            h = ahead(step, gap)
            miss = fs[j].p0[y] - h.P[step.z, min(int(round(gap / STEP_S)), h.P.shape[1] - 1)]
            trail[c - 1], lead[c] = 0.5 * miss, -0.5 * miss
    for c, (j, y, _, step) in enumerate(chain):
        q = fs[j]
        g = np.arange(q.f[0], q.f[-1] + 1)
        t = (g - q.f[0]) / fps
        w = (t / max(t[-1], 1e-6))[:, None]
        p = q.p0[y] + q.v0[y] * t[:, None] + 0.5 * q.acc[y] * t[:, None] ** 2 + lead[c] * (1 - w) + trail[c] * w
        _put(out, g, p, True)
        out.used.append(q)
        if step is None:
            continue
        a = fs[step.i]
        end = a.f[-1] / fps
        gap = (q.f[0] - a.f[-1]) / fps
        g = np.arange(a.f[-1] + 1, q.f[0])
        s = (g - a.f[-1]) / fps
        if step.kind == "break":
            out.breaks += 1
            out.lost.append(q.f[0] / fps)
            # what is sure all the same: where it was going until it came down or stopped
            _alone_to_the_end(out, near[step.i], step.x, a, fps, min(gap, 1.2))
            continue
        h = ahead(step, gap)
        P, N = h.P[step.z], h.N[step.z]
        state = step.state
        if step.kind == "alone":
            m = min(int(round(gap / STEP_S)), len(P) - 1)
            to = q.p0[y] + lead[c]
            v = None
            if gap >= 0.15 and a.net is None:
                # somebody hits it next: it was good, so it came down before the glass
                on = next((z[3].kind for z in chain[c + 1 :] if z[3].kind != "alone"), "") == "hit"
                for good in (True, False) if on and state < OUT else (False,):
                    v = again(a.p1[step.x], h.V[step.z, 0], gap, to, state, good, still)
                    if v is not None:
                        break
            if v is not None:
                P, _, N = (x[0] for x in let_go(a.p1[step.x][None], v[None], gap + STEP_S, None, still))
                m = min(m, len(P) - 1)
            shift = to - P[m]
            _put(out, g, _way(P, s, gap, trail[c - 1], shift), False)
            _touches(out, P, N, end, m, shift)
            continue
        k = step.at
        th = k * STEP_S
        b = gap - th
        pb = _came(q, np.array([b]))[y, 0]
        u = np.clip(th / max(gap, 1e-6), 0.5, 1.0)
        at = P[k] * (1 - u) + pb * u
        at[2] = max(at[2], RADIUS)
        good = h.S[step.z, k, state] != OUT
        v = again(a.p1[step.x], h.V[step.z, 0], th, at, state, good, still) if a.net is None else None
        if v is not None:
            P, _, N = (x[0] for x in let_go(a.p1[step.x][None], v[None], th + STEP_S, None, still))
        before = s <= th
        _put(out, g[before], _way(P, s[before], th, trail[c - 1], at - P[k]), False)
        r = gap - s[~before]
        glass, part = q.glass[y], r / max(b, 1e-6)
        p = _came(q, r)[y]
        if glass < b:
            # its way from the glass on is known, the racket's place is less so
            r2 = np.minimum(r, glass)[:, None]
            after = q.p0[y] - q.v_glass[y] * r2 + 0.5 * q.acc[y] * r2**2
            p = np.where((r <= glass)[:, None], after, p)
            part = np.maximum(r - glass, 0) / max(b - glass, 1e-6)
            w = q.p0[y] - q.v_glass[y] * glass + 0.5 * q.acc[y] * glass**2
            out.touches.append(Touch(q.f[0] / fps - glass, "glass", w, False))
        p = p + (at - pb) * part[:, None]
        _put(out, g[~before], p, False)
        _touches(out, P, N, end, k, at - P[k])
        out.touches.append(Touch(end + th, "hit", at, True, step.who))
    j, y = chain[-1][:2]
    _alone_to_the_end(out, near[j], y, fs[j], fps, 1.2)
    out.touches.sort(key=lambda q: q.t)


def _alone_to_the_end(out: Ball, h: _Ahead, y: int, q: Flight, fps: float, most: float) -> None:
    """After a last sight, until the ball would bounce twice."""
    P, N = h.P[y], h.N[y]
    twice = np.flatnonzero(N[:, 0] > 1)
    m = min(int(twice[0]) if len(twice) else len(P) - 1, int(most / STEP_S))
    g = np.arange(q.f[-1] + 1, q.f[-1] + m * STEP_S * fps)
    k = ((g - q.f[-1]) / fps / STEP_S).round().astype(int)
    _put(out, g, P[np.minimum(k, len(P) - 1)], False)
    _touches(out, P, N, q.f[-1] / fps, m, None, q.net is not None)


# ------------------------------------------------------------------ the net
def net_hits(moves: np.ndarray, fps: float) -> np.ndarray:
    """(m, 3): when something made more than two metres of the net shake, where along it, and how much. Players who
    walk in front of it change less of it, and not at once."""
    n = max(2, int(round(0.3 * fps)))
    if len(moves) < 2 * n + 1:
        return np.zeros((0, 3))
    w = np.stack([np.median(moves[:, j - 3 : j + 4], 1) for j in range(3, moves.shape[1] - 3)], 1)
    sums = np.cumsum(np.r_[np.zeros((1, w.shape[1])), w], 0)
    k = np.arange(n, len(w) - n)
    jump = (sums[k + n] - sums[k]) / n - 2 * (sums[k] - sums[k - n]) / n
    e = jump.max(1)
    out = []
    while e.max() > NET_MAY:
        i = int(e.argmax())
        row = np.maximum(jump[i], 0)
        x = 0.45 + 0.35 * (3 + (row * np.arange(len(row))).sum() / row.sum())
        out.append((k[i] / fps, x, float(e[i])))
        e[max(0, i - int(fps)) : i + int(fps)] = -np.inf
    # a soft ball, or one behind a player: less than a metre of the net, but at once. Kept under NET_MAY, see _rolled
    two = (moves[:, 1:] + moves[:, :-1]) / 2
    k = np.arange(3, len(two) - 3)
    jump = np.min([two[k + i] for i in range(3)], 0) - np.max([two[k - i] for i in (1, 2, 3)], 0)
    e = jump.max(1)
    for t, _, _ in out:
        e[np.abs(k / fps - t) < 0.5] = -np.inf
    while e.max() > NET_STIRS:
        i = int(e.argmax())
        out.append((k[i] / fps, 0.45 + 0.35 * (int(jump[i].argmax()) + 0.5), min(float(e[i]), NET_MAY - 1)))
        e[max(0, i - int(0.3 * fps)) : i + int(0.3 * fps)] = -np.inf
    return np.array(sorted(out)).reshape(-1, 3)


def _rolled(cam: Camera, trs: list[np.ndarray], nets: np.ndarray, fps: float) -> tuple[np.ndarray, list]:
    """The nets hit: those that shook, and those that only stirred when a ball then rolls away from there, slowly, on
    one side. Such a ball is no flight, so nothing else would tell. And these balls: when the net was hit, frames, places
    and the track."""
    out, rolls = [], []
    for t, x, much in nets:
        for no, tr in enumerate(trs):
            q = tr[(tr[:, 0] > (t + 0.1) * fps) & (tr[:, 0] < (t + 2 * ROLL_S) * fps)]
            if len(q) < 8 or q[0, 0] > (t + ROLL_S) * fps:
                continue
            p = cam.to_court(q[:, 1:3], RADIUS)
            off = np.abs(p[:, 1] - NET_Y)
            speed = np.linalg.norm(p[-1] - p[0]) / (q[-1, 0] - q[0, 0]) * fps
            one_side = (np.sign(p[:, 1] - NET_Y) == np.sign(p[-1, 1] - NET_Y)).mean() > 0.8
            near = off[:3].mean() < ROLL_M and abs(p[0, 0] - x) < ROLL_M
            if near and one_side and speed < ROLL_SPEED and off[-3:].mean() > off[:3].mean():
                much = max(much, NET_SHAKES)
                rolls.append((t, q[:, 0], np.c_[p[:, :2], np.full(len(p), RADIUS)], no))
                break
        if much >= NET_MAY:
            out.append((t, x, much))
    return np.array(out).reshape(-1, 3), rolls


def _draw_rolls(out: Ball, rolls: list, fps: float) -> None:
    """A ball that fell from the net is where it is seen, on the floor."""
    for t, f, p, _ in rolls:
        hit = next((k for k in out.touches if k.kind == "net" and abs(k.t - t) < 0.15), None)
        if hit is None or any(k.kind == "hit" and hit.t < k.t < f[-1] / fps for k in out.touches):
            continue
        # just after the net it may still be in the air, and look further than it is
        p = p.copy()
        p[:, 1] = np.minimum(p[:, 1], hit.p[1]) if hit.p[1] < NET_Y else np.maximum(p[:, 1], hit.p[1])
        fall = np.sqrt(max(hit.p[2] - RADIUS, 0.01) / 4.9)
        g = np.arange(np.ceil(hit.t * fps), f[0])
        s = g / fps - hit.t
        w = (s / max(f[0] / fps - hit.t, 1e-6))[:, None]
        way = hit.p * (1 - w) + p[0] * w
        way[:, 2] = np.maximum(hit.p[2] - 4.9 * s**2, RADIUS)
        _put(out, g, way, False)
        g = np.arange(f[0], f[-1] + 1)
        _put(out, g, np.stack([np.interp(g, f, p[:, i]) for i in range(3)], 1), True)
        out.touches = [k for k in out.touches if not hit.t < k.t <= f[-1] / fps]
        down = hit.p + (p[0] - hit.p) * min(1.0, fall / max(f[0] / fps - hit.t, 1e-6))
        out.touches.append(Touch(hit.t + fall, "floor", np.r_[down[:2], RADIUS], False))
        out.touches.sort(key=lambda k: k.t)


def _stopped(cam: Camera, trs: list[np.ndarray], nets: np.ndarray, fps: float) -> list[Flight]:
    """The flights that may have ended in the net: what a track shows until the net shook."""
    out, had = [], set()
    for t, _, much in nets:
        for no, tr in enumerate(trs):
            s = tr[:, 0] / fps
            if s[0] > t or s[-1] < t - 0.45 or (much < NET_SHAKES and s[-1] < t - 0.12):
                continue
            for early in (0.5, 1.5):
                cut = tr[tr[:, 0] <= t * fps - early]
                if len(cut) < MIN_POINTS or (no, len(cut)) in had:
                    continue
                had.add((no, len(cut)))
                # the last one may be the ball held by the net for a moment: then it is the one before
                for q in flights(cam, cut, fps, no)[-2:]:
                    end = q.f[-1] / fps
                    if t - end < 0.45:
                        out.append(Flight(q.f, q.uv, no, net=max(float(t) - 0.02, end)))
    return out


def follow(cands, fps: float, cam: Camera, pr: Pairs, t0: float, t1: float, heard=None, nets=None, thuds=None) -> Ball:
    """The ball between two moments of a video, seconds. `heard`: the times of the sudden sounds, on the clock of the
    pictures (see sound_lag). `nets`: see net_hits. `thuds`: those that were the glass under the camera."""
    c = cands[(cands[:, 0] >= t0 * fps) & (cands[:, 0] <= t1 * fps)]
    trs = tracks(c, fps)
    fs = [q for k, tr in enumerate(trs) for q in flights(cam, tr, fps, k)]
    rolls: list = []
    if nets is not None:
        nets, rolls = _rolled(cam, trs, nets[(nets[:, 0] > t0) & (nets[:, 0] < t1)], fps)
        fs = [q for q in fs if not any(q.track == no and q.f[-1] >= f[0] for _, f, _, no in rolls)]
        fs += _stopped(cam, trs, nets, fps)
    fs = [q for q in fs if in_cage(cam, q, fps)]
    out = read(fs, fps, cam, pr, np.zeros(0) if heard is None else heard, t0, t1, nets is not None, thuds)
    _draw_rolls(out, rolls, fps)
    return out


def sound_lag(got: list[Ball], heard: np.ndarray, fps: float, cam: Camera) -> float:
    """How late the sound track is on the pictures, seconds; 0 when the hits do not say it clearly."""
    t = [k.t + np.linalg.norm(k.p - cam.centre) / SOUND for g in got for k in g.touches if k.kind == "hit"]
    if len(t) < 20 or not len(heard):
        return 0.0
    lags = np.arange(-0.6, 0.6, 0.02)
    n = np.array([(np.abs(heard[None] - np.array(t)[:, None] - x).min(1) < 0.05).sum() for x in lags])
    if n.max() < 2.0 * n.mean() + 3:
        return 0.0
    top = n >= n.max() - 1
    return float(lags[top].mean()) if np.ptp(lags[top]) < 0.15 else float(lags[n.argmax()])
