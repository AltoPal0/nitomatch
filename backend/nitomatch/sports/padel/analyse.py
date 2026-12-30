"""A padel video from end to end: people and ball (kept on disk), pairs, rallies, tactics, tactics.json."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import detect, flight, limits, rallies, tactics
from .court import LENGTH, WIDTH, Camera, fit_camera
from .players import Pairs, pairs


def camera_of(folder: Path) -> Camera:
    """The camera of a folder: camera.json, else fitted from the marks of marks.json."""
    kept = folder / "camera.json"
    if kept.exists():
        return Camera.from_dict(json.loads(kept.read_text()))
    m = json.loads((folder / "marks.json").read_text())
    cam = fit_camera(m["marks"], m["width"], m["height"], m.get("walls"))
    kept.write_text(json.dumps(cam.to_dict()))
    return cam


def seen(video: Path, cam: Camera, say=print) -> tuple[detect.People, np.ndarray, float, np.ndarray, np.ndarray]:
    """People, ball candidates, frames a second, sounds and what the net does; each is read once and kept next to the video."""
    a, b, c, d = (video.with_suffix(s) for s in (".bodies.npz", ".balls.npz", ".sound.npz", ".net.npz"))
    if not a.exists():
        say(f"{video.name}: players...")
        p = detect.bodies(video, cam)
        np.savez(a, rows=p.rows, n=p.n, hz=p.hz)
    if not b.exists():
        say(f"{video.name}: ball...")
        got, fps = detect.ball(video, cam)
        np.savez(b, ball=got, fps=fps)
    if not c.exists() or np.load(c)["sound"].shape[1] < 3:  # one read before the low notes were measured
        np.savez(c, sound=rallies.sounds(video))
    if not d.exists():
        say(f"{video.name}: net...")
        np.savez_compressed(d, net=detect.net_moves(video, cam))
    p, q = np.load(a), np.load(b)
    who = detect.placed(detect.Bodies(float(p["hz"]), int(p["n"]), p["rows"]), cam)
    return who, q["ball"], float(q["fps"]), np.load(c)["sound"], np.load(d)["net"]


def balls_of(
    found, ball: np.ndarray, fps: float, cam: Camera, pr: Pairs, heard: np.ndarray, nets: np.ndarray
) -> tuple[list[rallies.Rally], list[flight.Ball]]:
    """The rallies from their serve to their end, and the ball of each, in metres. Twice: the hits first tell how late
    the sound track is."""
    sudden = heard[heard[:, 1] > 0.5, 0] if len(heard) else np.zeros(0)
    first = [flight.follow(ball, fps, cam, pr, max(0.0, r.t0 - 1), r.t1 + 1.5, nets=nets) for r in found]
    lag = flight.sound_lag(first, sudden, fps, cam)
    sudden, thuds = sudden - lag, rallies.thuds(heard) - lag
    out, balls = [], []
    for i, r in enumerate(found):
        # as far as the rallies next to it
        a = max(r.t0 - limits.AROUND_S, out[-1].t1 if out else 0.0, 0.0)
        z = min(r.t1 + limits.AROUND_S, found[i + 1].t0 - 0.5 if i + 1 < len(found) else np.inf)
        b = flight.follow(ball, fps, cam, pr, a, max(z, r.t1), sudden, nets, thuds)
        r = limits.settle(r, b, fps)
        if r is None:
            continue
        r.t0 = max(r.t0, out[-1].t1 if out else 0.0)
        out.append(r)
        around = b.between(r.t0 - 1, r.t1 + 1.5, fps)
        around.breaks = sum(bool(r.t0 < t < (r.dead or r.t1)) for t in around.lost)
        balls.append(around)
    return out, balls


def ball_json(b: flight.Ball, fps: float) -> dict:
    """A place for each picture, null where the ball is lost; whether it was seen there; and its touches."""
    p = b.p.copy()
    p[:, 2] = np.maximum(p[:, 2], flight.RADIUS)
    p[:, 1] = np.clip(p[:, 1], 0, LENGTH)
    inside = p[:, 2] < flight.SIDE_H
    p[inside, 0] = np.clip(p[inside, 0], 0, WIDTH)
    return {
        "t0": round(float(b.f[0]) / fps, 3),
        "hz": fps,
        "p": [None if np.isnan(q[0]) else q.tolist() for q in np.round(p, 2)],
        "seen": b.seen.astype(int).tolist(),
        "touches": [{"t": round(k.t, 2), "kind": k.kind, "p": np.round(k.p, 2).tolist()} for k in b.touches],
        "breaks": b.breaks,
    }


def read(video: Path, cam: Camera, say=print) -> tuple[Pairs, list[rallies.Rally], list[dict]]:
    people, ball, fps, heard, net = seen(video, cam, say)
    pr = pairs(people, cam)
    found = rallies.find(pr, heard, rallies.moving_ball(ball, fps, pr.n, pr.hz, cam))
    found, balls = balls_of(found, ball, fps, cam, pr, heard, flight.net_hits(net, fps))
    return pr, found, [ball_json(b, fps) for b in balls]


def analyse(video: Path, offset_s: float = 0.0, say=print) -> dict:
    """`offset_s`: where this video starts in the whole match (an extract)."""
    cam = camera_of(video.parent)
    pr, found, balls = read(video, cam, say)
    kb = tactics.knowledge()
    out, count = [], Counter()
    for r, b3 in zip(found, balls):
        ms = tactics.mistakes(replace(r, t1=r.dead or r.t1), pr, kb)
        count.update((m.rule, m.end) for m in ms)
        a, b = max(0, int((r.t0 - 1) * pr.hz)), min(pr.n, int((r.t1 + 1.5) * pr.hz))
        xy = np.round(pr.xy[:, :, a:b].reshape(4, -1, 2), 2)
        out.append(
            {
                **r.to_json(),
                "mistakes": [m.to_json() for m in ms],
                "ball": b3,
                "path": {
                    "t0": round(a / pr.hz, 3),
                    "hz": pr.hz,
                    # the near pair, then the far one
                    "xy": [[None if np.isnan(q[0]) else q.tolist() for q in s] for s in xy],
                    "guessed": pr.guessed[:, :, a:b].reshape(4, -1).astype(int).tolist(),
                },
            }
        )
    res = {
        "sport": "padel",
        "video": video.name,
        "offset_s": offset_s,
        "duration_s": round(pr.n / pr.hz, 1),
        "rallies": out,
        "count": {rule: [count[(rule, 0)], count[(rule, 1)]] for rule in kb["rules"]},
    }
    video.with_suffix(".tactics.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    return res
