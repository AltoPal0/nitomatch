"""A rally goes from its serve until the ball is dead, whatever part of it was noticed first."""

import json

import numpy as np
import pytest

from nitomatch.sports.padel import analyse, flight, limits
from nitomatch.sports.padel.flight import Ball, Touch
from nitomatch.sports.padel.rallies import Rally

FPS = 25.0
NEAR, FAR = 3.0, 17.0


def hit(t, end):
    return Touch(t, "hit", np.array([5.0, FAR if end else NEAR, 1.0]), True, (end, 0))


def floor(t, y):
    return Touch(t, "floor", np.array([5.0, y, 0.0]))


def glass(t, y):
    return Touch(t, "glass", np.array([5.0, y, 1.0]))


def ball(touches, lost=(), seconds=30):
    """The ball goes straight from a touch to the next, always seen."""
    f = np.arange(seconds * FPS)
    t = [k.t for k in touches]
    p = np.stack([np.interp(f / FPS, t, [k.p[i] for k in touches]) for i in range(3)], 1)
    return Ball(f, p, np.ones(len(f), bool), list(touches), len(lost), [], list(lost))


LONG = [hit(5, 1), floor(6, 4), hit(6.5, 0), hit(8, 1), floor(11, 4), hit(12, 0), floor(13, 16), glass(13.4, 20)]


def test_from_the_serve_to_the_second_bounce():
    b = ball([*LONG, floor(14, 18)])
    r = limits.settle(Rally(8.5, 11.0, 0, 1, 2, True), b, FPS)
    assert r.t0 == pytest.approx(5.0) and r.server_end == 1 and r.hits == 4
    assert r.dead == pytest.approx(14) and r.t1 == pytest.approx(14 + limits.AFTER_S)


def test_the_ball_lost_for_a_moment_does_not_cut_the_rally():
    b = ball([*LONG, floor(14, 18)], lost=[10.0])
    r = limits.settle(Rally(8.5, 13.0, 1, 0, 2, True), b, FPS)
    assert (r.t0, r.hits) == (pytest.approx(5.0), 4)


def test_a_ball_given_back_to_the_server_is_not_the_rally():
    b = ball(
        [hit(5, 1), floor(6, 4), floor(9.7, NEAR), hit(10, 0), floor(11, 16), hit(11.5, 1), floor(12.5, 12)], [9.5]
    )
    r = limits.settle(Rally(10.2, 12.5, 0, 0, 2, True), b, FPS)
    assert r.t0 == pytest.approx(10.0) and r.server_end == 0 and r.hits == 2


def test_nobody_hit_a_ball():
    assert limits.settle(Rally(5, 8, 0, 0, 1, True), ball([floor(5, 4), floor(6, 5)]), FPS) is None


@pytest.mark.parametrize(
    ("after", "dead"),
    [
        ([floor(2, 16), glass(2.3, 20)], None),
        ([glass(2, 20), floor(2.3, 18)], 2),
        ([floor(2, 16), floor(2.8, 17)], 2.8),
        ([floor(2, 6)], 2),
        ([Touch(2, "net", np.array([5.0, 9.9, 0.5]))], 2),
        ([Touch(2, "glass", np.array([5.0, 20.0, 1.0]), sure=False)], None),
    ],
)
def test_when_a_ball_is_dead(after, dead):
    assert limits.dead_at(hit(1, 0), after) == dead


def test_floor_and_glass_at_once_is_not_a_good_ball():
    P = np.array([[[5.0, 15.0, 1.0], [5.0, 19.9, 0.1]]])
    N = np.array([[[0, 0, 0], [1, 1, 0]]])
    assert flight.rules(P, N)[0, 1, 0] == flight.OUT


def test_only_the_losses_during_play_are_counted(monkeypatch):
    b = ball([*LONG, floor(14, 18)], lost=[np.float64(4.5), np.float64(10.0), np.float64(14.5)])
    monkeypatch.setattr(flight, "follow", lambda *a, **k: b)
    monkeypatch.setattr(flight, "sound_lag", lambda *a: 0.0)
    found = [Rally(8.5, 13.0, 1, 0, 2, True)]
    out, balls = analyse.balls_of(found, None, FPS, None, None, np.zeros((0, 2)), None)
    assert len(out) == 1 and json.loads(json.dumps(analyse.ball_json(balls[0], FPS)))["breaks"] == 1
