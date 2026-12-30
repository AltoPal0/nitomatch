"""The padel engine on made-up courts and positions: no video, no model."""

import numpy as np
import pytest

from nitomatch.sports.padel.court import LENGTH, MARKS, WIDTH, Camera, fit_camera
from nitomatch.sports.padel.detect import People, man_sized
from nitomatch.sports.padel.players import Pairs, pairs
from nitomatch.sports.padel.rallies import Rally, find
from nitomatch.sports.padel.tactics import knowledge, mistakes, spans

HZ = 6.25


def camera() -> Camera:
    a = np.arctan2(2.9, 11.0) + np.pi / 2
    return Camera(1920, 1080, 0.97, -0.27, -0.1, np.array([a, 0.0, 0.0]), np.array([5.0, -0.3, 2.9]))


def court(paths: list, seconds: float = 12.0) -> Pairs:
    """Four players: a fixed (x, y), or a function of the seconds."""
    t = np.arange(int(seconds * HZ)) / HZ
    xy = np.array([[(p(s) if callable(p) else p) for s in t] for p in paths], float).reshape(2, 2, len(t), 2)
    return Pairs(HZ, xy, np.zeros((2, 2, len(t)), bool))


def rules(p: Pairs, end: int, **kw) -> set:
    r = Rally(0.0, p.n / p.hz, **kw)
    return {m.rule for m in mistakes(r, p) if m.end == end}


FAR = [(3.0, 12.6), (7.0, 12.6)]  # both well placed at the net


def test_camera_goes_there_and_back():
    cam = camera()
    p = np.array([[1.0, 4.0, 0], [5, 10, 0], [9, 19, 0]])
    assert np.allclose(cam.to_court(cam.project(p)), p[:, :2], atol=1e-3)


def test_camera_is_found_from_the_marks_of_the_court():
    true = camera()
    px = {k: true.project([v])[0].tolist() for k, v in MARKS.items()}
    got = fit_camera(px, 1920, 1080)
    p = np.array([[2.0, 5.0, 0], [8, 15, 0], [5, 19, 0]])
    assert np.allclose(got.to_court(true.project(p)), p[:, :2], atol=0.05)
    with pytest.raises(ValueError):
        fit_camera({"nope": [0, 0]}, 1920, 1080)


def test_a_reflection_is_not_a_player():
    cam = camera()
    at = np.array([5.0, 6.0])
    foot, head = cam.project([[*at, 0], [*at, 1.75]])
    man = np.array([foot[0] - 40, head[1], foot[0] + 40, foot[1]])
    ghost = man.copy()
    ghost[1] = foot[1] - 0.3 * (foot[1] - head[1])
    assert man_sized(cam, at, man) and not man_sized(cam, at, ghost)


def test_a_pair_together_at_the_net_makes_no_mistake():
    p = court([(3.0, 7.4), (7.0, 7.2), (3.0, 18.0), (7.0, 18.2)], 6)
    assert rules(p, 0) == set()


def test_going_up_alone_and_staying_up_are_told_apart():
    def up(t):
        return (3.0, min(1.8 + max(0, t - 4) * 2.5, 7.3))

    def back(t):
        return (3.0, max(7.3 - max(0, t - 4) * 2.5, 1.8))

    assert "alone_at_net" in rules(court([up, (7.0, 1.8), *FAR]), 0)
    got = rules(court([back, (7.0, 7.3), *FAR]), 0)
    assert "left_behind" in got and "alone_at_net" not in got


def test_the_server_may_be_back_while_the_partner_waits_at_the_net():
    def server(t):
        return (3.0, min(2.8 + max(0, t - 0.5) * 2.0, 7.2))

    p = court([server, (7.0, 7.2), (3.0, 18.0), (7.0, 18.0)], 6)
    assert rules(p, 0, server_end=0, server_slot=0) == set()


def test_hole_middle_and_same_side():
    assert "hole_in_middle" in rules(court([(1.5, 7.3), (8.5, 7.3), *FAR]), 0)

    def doubling_up(t):
        return (7.0, 7.3) if 4 < t < 7 else (3.0, 7.3)

    assert "same_side" in rules(court([doubling_up, (8.2, 7.3), *FAR]), 0)
    # side by side when it ends: they tap hands
    assert "same_side" not in rules(court([(7.0, 7.3), (8.2, 7.3), *FAR]), 0)


def test_mid_court_is_for_crossing():
    p = court([(3.0, 4.7), (7.0, 4.7), *FAR])
    got = [m for m in mistakes(Rally(0.0, 12.0), p) if m.rule == "no_mans_land"]
    assert len(got) == 1 and got[0].slots == [0, 1]  # both of them there: one mistake, not two

    def crossing(t):
        return (3.0, min(1.8 + max(0, t - 3) * 2.2, 7.3))

    assert "no_mans_land" not in rules(court([crossing, crossing, *FAR]), 0)


def test_nobody_takes_the_net():
    p = court([(3.0, 2.0), (7.0, 2.0), (3.0, 18.0), (7.0, 18.0)])
    assert "net_left_free" in rules(p, 0) and "net_left_free" in rules(p, 1)


def test_near_player_gone_under_the_camera_is_at_the_back():
    n = 30
    rows = []
    for i in range(n):
        rows.append([i, 7.0, 7.0, 0.9, 0, 0, 0, 0, 0])
        if not 10 <= i < 20:
            rows.append([i, 3.0, 2.4, 0.9, 0, 0, 0, 0, 0])
        rows += [[i, 3.0, 13.0, 0.9, 0, 0, 0, 0, 0], [i, 7.0, 13.0, 0.9, 0, 0, 0, 0, 0]]
    p = pairs(People(HZ, n, np.array(rows, np.float32)))
    slot = int(np.nanmean(p.xy[0, 1, :, 0]) < np.nanmean(p.xy[0, 0, :, 0]))
    assert p.guessed[0, slot, 12:18].all() and p.xy[0, slot, 15, 1] < 2.0
    assert not p.guessed[0, 1 - slot].any() and not p.guessed[1].any()


def test_a_rally_is_found_from_its_sounds_and_ball():
    def server(t):
        return (3.0, 2.6 if t < 10 else min(2.6 + (t - 10) * 1.8, 7.0))

    p = court([server, (7.0, 7.0), (3.0, 17.5), (7.0, 17.5)], 30)
    heard = np.array([(t, 0.9) for t in np.arange(10, 19, 1.1)])
    ball = np.where((np.arange(p.n) / HZ > 10) & (np.arange(p.n) / HZ < 19), 0.8, 0.0)
    got = find(p, heard, ball)
    assert len(got) == 1 and abs(got[0].t0 - 10) < 1.2 and abs(got[0].t1 - 19) < 1.5
    assert got[0].server_end == 0
    assert find(p, np.zeros((0, 2)), np.zeros(p.n)) == []


def test_spans_bridge_a_short_break():
    on = np.array([1] * 6 + [0] + [1] * 6 + [0] * 8 + [1] * 2, bool)
    assert spans(on, HZ, 1.0) == [(0, 13)]


def test_every_rule_is_written_in_both_languages():
    for k in knowledge()["rules"].values():
        for what in ("title", "text", "advice"):
            assert set(k[what]) == {"fr", "en"} and all(k[what].values())
        assert 1 <= k["weight"] <= 3
    assert WIDTH == 10 and LENGTH == 20
