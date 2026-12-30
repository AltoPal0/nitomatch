"""Where a rally begins and ends, from the ball's story: from the serve until the ball is dead.

rallies.py finds the moments of play from what is heard and seen, and both go quiet during a lob. The ball's story
(flight.py) goes on: a rally is a run of hits that lead to one another, as long as the ball stays good.
"""

from __future__ import annotations

from dataclasses import dataclass


from .court import NET_Y
from .flight import Ball, Touch
from .rallies import Rally

LONGEST_S = 6.0  # between two hits of a rally: a high lob, the glass, and the hit
PLAYED_ON_S = 1.5  # a hit this soon after the ball looked dead: the players judged it good
DEAD_BY_S = 4.5  # after a hit: a touch later than this is of another story
SERVE_S = 0.8  # from a serve to its bounce
AFTER_S = 1.5  # kept after the ball is dead
AROUND_S = 9.0  # looked at before and after what rallies.py found


@dataclass
class _Run:
    hits: list[Touch]
    over: float | None = None  # when the ball was dead after the last of them


def dead_at(hit: Touch, after: list[Touch]) -> float | None:
    """When the ball sent by a hit is dead, if it is: in the net, down on its own side, on the glass before the floor,
    or down twice. Only touches the story is sure of count."""
    own, down = hit.slot[0], 0
    for k in after:
        if not k.sure or k.kind == "hit":
            continue
        if k.t > hit.t + DEAD_BY_S:
            break
        there = int(k.p[1] > NET_Y) != own
        if k.kind == "net" or (k.kind == "floor" and not there) or (k.kind == "glass" and there and not down):
            return k.t
        if k.kind == "floor":
            down += 1
            if down == 2:
                return k.t
    return None


def runs(b: Ball, a: float, z: float, fps: float) -> list[_Run]:
    """The hits, in runs. A ball lost in between breaks one, but around [a, z], where play was heard and seen."""
    hits = [k for k in b.touches if k.kind == "hit"]
    out: list[_Run] = []
    for i, h in enumerate(hits):
        if i:
            last = hits[i - 1]
            between = [k for k in b.touches if last.t < k.t < h.t]
            over = dead_at(last, between)
            lost = any(last.t < t <= h.t for t in b.lost or [])
            on = h.t - last.t <= LONGEST_S and (over is None or (h.t - over < PLAYED_ON_S and not lost))
            if on and lost:
                on = h.t > a - 1 and last.t < z + 1 and not _served(b, h, fps)
            if on:
                out[-1].hits.append(h)
                continue
            out[-1].over = over
        out.append(_Run([h]))
    if out:
        out[-1].over = dead_at(hits[-1], [k for k in b.touches if k.t > hits[-1].t])
    return out


def _served(b: Ball, h: Touch, fps: float) -> bool:
    """Did the one who hit the ball drop it just before: whatever came earlier was another rally, or a ball given back."""
    own = [k for k in b.touches if k.kind == "floor" and 0 < h.t - k.t < 0.5 and int(k.p[1] > NET_Y) == h.slot[0]]
    return bool(own) and not _coming_in(b, h, fps)


def _coming_in(b: Ball, h: Touch, fps: float) -> bool:
    """Had somebody sent the ball, unseen, to the one who hit it: it was seen coming from afar. A server drops it."""
    f = b.f / fps
    since = max([h.t - 1.8, *(t for t in b.lost or [] if t < h.t)])
    p = b.p[(f >= since) & (f < h.t) & b.seen]
    away = (p[:, 1] - h.p[1]) * (1 if h.slot[0] == 0 else -1)
    return bool((away > 5.0).sum() >= 3)


def settle(r: Rally, b: Ball, fps: float) -> Rally | None:
    """The same rally from its serve to its end; None when nobody hits a ball in it."""
    found = [q for q in runs(b, r.t0, r.t1, fps) if q.hits[-1].t > r.t0 - 1 and q.hits[0].t < r.t1 + 0.5]
    if not found:
        return None
    run = max(found, key=lambda q: (sum(r.t0 - 1 < h.t < r.t1 + 1 for h in q.hits), len(q.hits)))
    first, last = run.hits[0], run.hits[-1]
    t0, end = first.t, first.slot[0]
    if _coming_in(b, first, fps):
        came = [k.t for k in b.touches if k.kind == "floor" and first.t - 2 < k.t < first.t]
        t0, end = (came[0] if came else first.t - 0.5) - SERVE_S, 1 - end
    if t0 - 4 < r.t0 < t0:
        t0 = r.t0
    if run.over is not None:
        t1 = run.over + AFTER_S
    else:
        after = [k.t for k in b.touches if last.t < k.t < last.t + 3]
        t1 = max([last.t + 1.0, min(r.t1, last.t + 5.0), *(t + 0.4 for t in after)])
    same = end == r.server_end
    slot = r.server_slot if same else (first.slot[1] if end == first.slot[0] else None)
    return Rally(max(0.0, float(t0)), float(t1), end, slot, len(run.hits), r.sure, run.over)
