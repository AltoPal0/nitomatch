"""What a pair did wrong tactically in a rally: where the partners stood, for how long.

Positions only, no ball: the rules are the ones a coach sees from the side of the court (go up together, slide
together, do not live at mid-court...). Each one is a condition on the pair, sample by sample, that must hold for a
while. Thresholds and texts are in knowledge/padel/tactics.yaml.

A mistake is not a cause: the rally may have been won anyway. `late` tells the ones still going on in the last
seconds of the rally, the likeliest to have decided it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import yaml

from nitobad.config import KNOWLEDGE_DIR

from .players import Pairs
from .rallies import Rally

BRIDGE_S = 0.35  # a condition broken for less than this goes on
LATE_S = 2.5
MOVED_S = 2.0  # who left the other: looked for this long before the gap opened


@dataclass
class Mistake:
    rule: str
    end: int  # the pair: 0 near the camera, 1 far
    t0: float  # seconds in the video
    t1: float
    gap: float  # the distance the rule speaks of, metres
    slots: list[int]  # the players concerned
    weight: int
    late: bool = False
    guessed: bool = False  # a player was under the camera for most of it
    text: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        d = {k: getattr(self, k) for k in ("rule", "end", "slots", "weight", "late", "guessed", "text")}
        return {**d, "t0": round(self.t0, 2), "t1": round(self.t1, 2), "gap_m": round(self.gap, 1)}


def knowledge() -> dict:
    return yaml.safe_load((KNOWLEDGE_DIR / "padel" / "tactics.yaml").read_text(encoding="utf-8"))


def spans(on: np.ndarray, hz: float, min_s: float) -> list[tuple[int, int]]:
    """Stretches (first, last + 1) where `on` holds for min_s seconds, small breaks bridged."""
    idx = np.flatnonzero(on)
    if not len(idx):
        return []
    cut = np.flatnonzero(np.diff(idx) > max(1, round(BRIDGE_S * hz)) + 1)
    first, last = np.r_[idx[0], idx[cut + 1]], np.r_[idx[cut], idx[-1]] + 1
    return [(int(a), int(b)) for a, b in zip(first, last) if (b - a) / hz >= min_s]


def mistakes(r: Rally, p: Pairs, kb: dict | None = None) -> list[Mistake]:
    kb = kb or knowledge()
    R, Z, G = kb["rules"], kb["zones"], kb["grace"]
    hz = p.hz
    a, b = max(0, int(r.t0 * hz)), min(p.n, int(np.ceil(r.t1 * hz)))
    if b - a < 3:
        return []
    t = np.arange(a, b) / hz - r.t0
    x, deep, guessed = p.xy[:, :, a:b, 0], p.from_net()[:, :, a:b], p.guessed[:, :, a:b]
    vel = np.linalg.norm(np.gradient(p.xy[:, :, a:b], 1 / hz, axis=2), axis=-1)
    out: list[Mistake] = []

    def add(rule: str, end: int, i: int, j: int, gap: np.ndarray | float, slots: list[int]) -> None:
        g = float(np.nanmedian(gap[i:j])) if isinstance(gap, np.ndarray) else float(gap)
        k = R[rule]
        m = Mistake(rule, end, r.t0 + t[i], r.t0 + t[min(j, len(t)) - 1] + 1 / hz, g, slots, k["weight"])
        m.late = bool(m.t1 >= r.t1 - LATE_S)
        m.guessed = bool(guessed[end, :, i:j].mean() > 0.25)
        m.text = _say(k["text"], m.gap, m.t1 - m.t0)
        out.append(m)

    with np.errstate(invalid="ignore"):
        net, back = deep < Z["net_m"], deep > Z["back_m"]
        for end in (0, 1):
            grace = G["serving_s"] if r.server_end == end else G["receiving_s"]
            free = t > grace
            dy, dx = np.abs(deep[end, 0] - deep[end, 1]), np.abs(x[end, 0] - x[end, 1])
            # one up, one back: who left the other says which mistake it is
            k = R["alone_at_net"]
            split = free & (dy > k["depth_gap_m"]) & (net[end].any(0)) & (deep[end].max(0) > Z["net_m"] + 1.2)
            for i, j in spans(split, hz, k["min_s"]):
                front = int(np.nanmean(deep[end, 0, i:j]) > np.nanmean(deep[end, 1, i:j]))
                w = max(0, i - round(MOVED_S * hz))
                went_back = deep[end, 1 - front, i] - deep[end, 1 - front, w]
                came_up = deep[end, front, w] - deep[end, front, i]
                rule = "left_behind" if went_back > max(came_up, 0.8) else "alone_at_net"
                add(rule, end, i, j, dy, [front, 1 - front])
            level = free & (dy < 2.5)
            both = ~guessed[end].any(0)
            for i, j in spans(
                level & both & (dx > R["hole_in_middle"]["side_gap_m"]), hz, R["hole_in_middle"]["min_s"]
            ):
                add("hole_in_middle", end, i, j, dx, [0, 1])
            for i, j in spans(level & both & (dx < R["same_side"]["side_gap_m"]), hz, R["same_side"]["min_s"]):
                add("same_side", end, i, j, dx, [0, 1])
            k = R["no_mans_land"]
            lo, hi = Z["net_m"] + k["margin_m"], Z["back_m"] - k["margin_m"]
            mid = free & (deep[end] > lo) & (deep[end] < hi) & (vel[end] < k["max_speed_mps"])
            each = np.zeros_like(mid)
            for s in (0, 1):
                for i, j in spans(mid[s], hz, k["min_s"]):
                    each[s, i:j] = True
            for i, j in spans(each.any(0), hz, k["min_s"]):  # both there at once: one mistake of the pair
                who = [s for s in (0, 1) if each[s, i:j].any()]
                add("no_mans_land", end, i, j, np.nanmean(np.where(each, deep[end], np.nan)[:, i:j]), who)
            for s in (0, 1):
                close = free & (deep[end, s] < R["too_close"]["net_m"])
                for i, j in spans(close, hz, R["too_close"]["min_s"]):
                    add("too_close", end, i, j, deep[end, s], [s])
            pinned = free & back[end].all(0) & net[1 - end].all(0)
            for i, j in spans(pinned, hz, R["pinned_back"]["min_s"]):
                add("pinned_back", end, i, j, deep[end].mean(0), [0, 1])
        everyone = (t > G["serving_s"]) & back.all((0, 1))
        for i, j in spans(everyone, hz, R["net_left_free"]["min_s"]):
            for end in (0, 1):
                add("net_left_free", end, i, j, deep[end].mean(0), [0, 1])
        k = R["server_stays_back"]
        if r.server_end is not None and r.server_slot is not None and t[-1] > k["after_s"]:
            i = int(np.searchsorted(t, k["after_s"]))
            d = deep[r.server_end, r.server_slot]
            if np.nanmin(d[: i + 1]) > Z["back_m"]:
                add("server_stays_back", r.server_end, 0, i + 1, float(d[i]), [r.server_slot])
    # at the very end these two are what people do once the point is over: tap hands, pick up the ball at the net
    out = [m for m in out if not (m.late and m.rule in ("same_side", "too_close"))]
    out.sort(key=lambda m: (m.t0, -m.weight))
    return out


def _say(text: dict, gap: float, dur: float) -> dict:
    return {
        "fr": text["fr"].format(gap=f"{gap:.1f}".replace(".", ","), dur=f"{dur:.1f}".replace(".", ",")),
        "en": text["en"].format(gap=f"{gap:.1f}", dur=f"{dur:.1f}"),
    }
