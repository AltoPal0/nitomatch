"""When the ball is in play: the rallies, from the sound, the ball in the picture and the players.

None of the three is enough. The sound of a racket is sudden and loud on this court, but the next courts play too and
players knock the ball back between points. The ball is seen in half of the pictures at best. The players stand in
serving order before a point, and walk between points. Together, sample by sample, they feed a two-state decoder (in
play / not), which wants a serve's set-up to start a rally.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .court import FAR_SERVICE, LENGTH, NEAR_SERVICE, NET_Y, WIDTH, Camera
from .players import Pairs

RATE = 16000
STEP_S = 0.005
BANDS = ((400, 1000), (1000, 2500), (2500, 6000))  # Hz
LOW_HZ, THUD_DB = 500, 18.0  # see thuds
LOUD = 0.62  # 0..1, how sudden a sound must be to be a racket's
HOLD_S = 2.8  # a ball is hit again within this, most of the time
STILL_PX, STILL_S = 12, 10  # candidates coming back to one spot in this many different seconds are no ball in play
MIN_RALLY_S = 2.0
# the decoder's weights, set on two annotated extracts and checked on a third (docs/padel.md)
W_SOUND, W_BALL = 0.7, 1.3
BALL_EVEN = 0.2  # the ball level that says neither yes nor no
BEYOND = 0.12  # worth of a ball seen where the next court shows through the far glass
W_POSED = 0.75  # against: standing in serving order, nobody moving: the point has not started
W_PICKUP = 1.0  # against: somebody at the net's tape, the ball is being picked up
NO_SERVE, ENTER, LEAVE = 4.0, 2.0, 2.6  # cost of a start without a serve's set-up, of any start, of any end


@dataclass
class Rally:
    t0: float  # the serve, seconds
    t1: float  # the last touch or so
    server_end: int | None = None
    server_slot: int | None = None
    hits: int = 0  # sudden sounds
    sure: float = 0.5  # 0..1
    dead: float | None = None  # when the ball was, before t1: nothing after it is play

    def to_json(self) -> dict:
        return {
            "t0": round(self.t0, 2),
            "t1": round(self.t1, 2),
            "server_end": self.server_end,
            "hits_heard": self.hits,
            "sure": round(self.sure, 2),
        }


# ------------------------------------------------------------------ what each sense says
def sounds(video: Path) -> np.ndarray:
    """(k, 3): seconds, 0..1 suddenness and how loud the low notes are (dB) of the sounds of the video; empty without a
    sound track. Same measure as the tennis engine's: how far each band jumps above the 20 to 80 ms before."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"]
    raw = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL, timeout=1800).stdout
    x = np.frombuffer(raw[: len(raw) // 2 * 2], np.int16).astype(np.float32) / 32768
    if len(x) < RATE:
        return np.zeros((0, 3))
    hop, size = int(RATE * STEP_S), 256
    n = (len(x) - size) // hop + 1
    freq = np.fft.rfftfreq(size, 1 / RATE)
    win = np.hanning(size).astype(np.float32)
    db, low = np.empty((len(BANDS), n), np.float32), np.empty(n, np.float32)
    for a in range(0, n, 20000):
        b = min(n, a + 20000)
        rows = np.lib.stride_tricks.sliding_window_view(x[a * hop : (b - 1) * hop + size], size)[::hop]
        p = np.abs(np.fft.rfft(rows * win, axis=1)) ** 2
        for k, (lo, hi) in enumerate(BANDS):
            db[k, a:b] = 10 * np.log10(p[:, (freq >= lo) & (freq < hi)].mean(1) + 1e-7)
        low[a:b] = 10 * np.log10(p[:, (freq > 0) & (freq < LOW_HZ)].mean(1) + 1e-7)
    before = np.full_like(db, -np.inf)
    for k in range(4, 17):
        before[:, k:] = np.maximum(before[:, k:], db[:, :-k])
    before[:, :16] = db[:, :16]
    rise = np.clip(np.clip(db - before, 0, 30).mean(0) / 18, 0, 1)
    pk = [i for i in np.flatnonzero(rise > 0.4) if rise[i] >= rise[max(0, i - 12) : i + 13].max()]
    return np.array([(i * STEP_S, rise[i], low[i : i + 13].max()) for i in pk]).reshape(-1, 3)


def thuds(heard: np.ndarray) -> np.ndarray:
    """When the glass under the camera was hit hard: far louder in the low notes than what is usually heard there."""
    return heard[heard[:, 2] > np.median(heard[:, 2]) + THUD_DB, 0] if len(heard) else np.zeros(0)


def moving_ball(cands: np.ndarray, fps: float, n: int, hz: float, cam: Camera) -> np.ndarray:
    """0..1 per sample: how much a ball flies over this court there. Marks and lost balls (always at the same place)
    and what is only seen through the far glass are left out; a flying ball leaves a chain of nearby points."""
    out = np.zeros(n)
    if not len(cands):
        return out
    cell = (cands[:, 1:3] // STILL_PX).astype(int)
    when: dict[tuple[int, int], set] = {}
    for (i, j), f in zip(cell, cands[:, 0]):
        when.setdefault((i, j), set()).add(int(f / fps))
    still = np.array(
        [len(set().union(*(when.get((i + a, j + b), set()) for a in (-1, 0, 1) for b in (-1, 0, 1)))) for i, j in cell]
    )
    # over this court: below the far glass's top line seen from here means nothing (the next court is behind it), so
    # only what is in front of the far half's floor or beside the glass counts fully
    foot = cam.project([[WIDTH / 2, LENGTH, 0]])[0, 1]
    c = cands[still < STILL_S]
    by: dict[int, np.ndarray] = {int(f): c[c[:, 0] == f] for f in np.unique(c[:, 0])}
    good = np.zeros(int(n * fps / hz) + 2)
    for f, now in by.items():
        for g in (f + 1, f + 2):
            if g not in by or f >= len(good):
                continue
            d = np.linalg.norm(by[g][None, :, 1:3] - now[:, None, 1:3], axis=2) / (g - f)
            # pixels a picture: slower is a lying ball, faster is another blob
            ok = (d > 2.5) & (d < 130)
            here = now[ok.any(1)]
            if len(here):
                good[f] = max(good[f], 1.0 if (here[:, 2] > foot).any() else BEYOND)
    k = max(1, round(fps * 1.0))
    smooth = np.convolve(good, np.ones(k) / k, "same")
    at = np.minimum((np.arange(n) * fps / hz).astype(int), len(smooth) - 1)
    return np.clip(smooth[at] / 0.35, 0, 1)


def set_up(p: Pairs) -> tuple[np.ndarray, np.ndarray]:
    """(2, n) and (2, n): how much each end looks about to serve (0..1), and which slot would. The server is behind
    the service line, near the middle or not, standing still; the receiver diagonally opposite is back too."""
    y, x = p.xy[..., 1], p.xy[..., 0]
    n = p.n
    looks, slot = np.zeros((2, n)), np.zeros((2, n), int)
    with np.errstate(invalid="ignore"):
        for end in (0, 1):
            behind = y[end] < NEAR_SERVICE + 0.4 if end == 0 else y[end] > FAR_SERVICE - 0.8
            other = 1 - end
            for s in (0, 1):
                left = x[end, s] < WIDTH / 2
                # diagonal: a server on the left (as filmed) serves to the receiver on the right
                facing = np.where(left[None], x[other] > WIDTH / 2 - 0.5, x[other] < WIDTH / 2 + 0.5)
                back = (np.abs(y[other] - NET_Y) > 5.0) & facing
                mate = np.abs(y[end, 1 - s] - NET_Y) < 6.6
                v = behind[s] * (0.3 + 0.2 * back.any(0) + 0.5 * mate)  # both back: receivers, most of the time
                better = v > looks[end]
                looks[end] = np.where(better, v, looks[end])
                slot[end] = np.where(better, s, slot[end])
    return looks, slot


# ------------------------------------------------------------------ in play or not
TOGETHER_M, TOGETHER_S, LOOK_BACK_S = 1.7, 0.6, 5.0


def _before_the_handshake(p: Pairs, t0: float, t1: float) -> float:
    """Partners side by side in the last seconds are tapping hands or talking: the point ended before that."""
    a, b = max(int(t0 * p.hz) + 1, int((t1 - LOOK_BACK_S) * p.hz)), min(p.n, int(t1 * p.hz) + 1)
    need = max(2, round(TOGETHER_S * p.hz))
    with np.errstate(invalid="ignore"):
        near = np.linalg.norm(p.xy[:, 0, a:b] - p.xy[:, 1, a:b], axis=-1) < TOGETHER_M
    near &= ~p.guessed[:, :, a:b].any(1)
    for i in range(max(0, b - a - need + 1)):
        if near[:, i : i + need].all(1).any():
            return max(t0, (a + i) / p.hz - 0.5)
    return t1


def find(p: Pairs, heard: np.ndarray, ball: np.ndarray) -> list[Rally]:
    n, hz = p.n, p.hz
    if not n:
        return []
    ts = np.arange(n) / hz
    loud = heard[heard[:, 1] >= LOUD] if len(heard) else np.zeros((0, 2))
    # time since the last racket and until the next one: both short in the middle of a rally
    since, until = np.full(n, 9.0), np.full(n, 9.0)
    if len(loud):
        k = np.searchsorted(loud[:, 0], ts, side="right")
        since = np.where(k > 0, ts - loud[np.maximum(k - 1, 0), 0], 9.0)
        until = np.where(k < len(loud), loud[np.minimum(k, len(loud) - 1), 0] - ts, 9.0)
    between = np.clip(1.6 - (since + until) / HOLD_S, -1, 1)
    busy = W_SOUND * between + W_BALL * (ball - BALL_EVEN)
    # in play the four are on the court, away from each other's end of the net, and they move
    speed = np.nanmean(np.linalg.norm(np.gradient(p.xy, 1 / hz, axis=2), axis=-1).reshape(4, n), axis=0)
    k = max(1, round(1.2 * hz))
    pace = np.convolve(np.nan_to_num(speed), np.ones(k) / k, "same")
    busy += 0.35 * np.clip((pace - 0.9) / 0.6, -1, 1)
    there = np.isfinite(p.xy[..., 0]).sum((0, 1))
    busy -= 0.5 * (there < 4) + 0.7 * (there < 3)
    looks, slot = set_up(p)
    posed = np.clip((looks.max(0) - 0.6) / 0.3, 0, 1) * np.clip((1.0 - pace) / 0.5, 0, 1)
    busy -= W_POSED * posed
    # somebody within a metre of the net: the point is over, the ball is being picked up
    with np.errstate(invalid="ignore"):
        at_tape = (p.from_net() < 1.0).any((0, 1)).astype(float)
    busy -= W_PICKUP * np.convolve(at_tape, np.ones(5) / 5, "same")
    w = max(1, round(0.8 * hz))
    ready = np.array([looks[:, max(0, i - w) : i + 1].max() for i in range(n)])
    # Viterbi over (out, in): getting in is cheap from a serve's set-up only
    enter = ENTER + NO_SERVE * (1 - ready)
    leave = LEAVE
    score = np.array([0.0, -enter[0]])
    back = np.zeros((n, 2), int)
    gain = busy * 6.25 / hz
    for i in range(1, n):
        a = np.array([score[0], score[1] - leave])
        b = np.array([score[0] - enter[i], score[1]])
        back[i] = a.argmax(), b.argmax()
        score = np.array([a.max(), b.max() + gain[i]])
    state = np.zeros(n, int)
    state[-1] = int(score[1] - leave / 2 > score[0])
    for i in range(n - 1, 0, -1):
        state[i - 1] = back[i, state[i]]
    d = np.diff(np.r_[0, state, 0])
    out = []
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        t0, t1 = a / hz, b / hz
        inside = loud[(loud[:, 0] >= t0 - 0.4) & (loud[:, 0] <= t1 + 0.4), 0]
        if len(inside):  # from the first racket to a moment after the last
            t0, t1 = max(t0 - 0.4, min(inside[0], t0 + 1.0)), max(t1, inside[-1])
        t1 = _before_the_handshake(p, t0, t1)
        if t1 - t0 < MIN_RALLY_S:
            continue
        r = Rally(float(t0), float(t1), hits=len(inside), sure=float(np.clip(0.35 + busy[a:b].mean(), 0.05, 1)))
        lo = slice(max(0, int((t0 - 1.0) * hz)), int((t0 + 0.4) * hz) + 1)
        both = looks[:, lo].mean(1)
        if both.max() > 0.5 and abs(both[0] - both[1]) > 0.08:
            r.server_end = int(both.argmax())
            r.server_slot = int(np.bincount(slot[r.server_end, lo], minlength=2).argmax())
        out.append(r)
    return out
