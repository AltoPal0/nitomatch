"""The ball in 3D and the players at the edge of the picture, on a made-up rally seen by a club's camera."""

import numpy as np
import pytest

from nitomatch.sports.padel import flight
from nitomatch.sports.padel.court import Camera
from nitomatch.sports.padel.detect import Bodies, placed
from nitomatch.sports.padel.players import Pairs, _blind, _in_the_cage
from nitomatch.sports.padel.rallies import thuds

FPS = 25.0
# a wide lens on top of the near glass
CAM = Camera(1920, 1080, 0.52, -0.25, 0.0, np.array([1.95, 0.0, 0.0]), np.array([5.0, -0.2, 2.9]))
PLACES = [(3.0, 3.0), (7.5, 4.0), (3.0, 17.0), (7.0, 16.5)]


def people(n=60):
    xy = np.repeat(np.array(PLACES, float).reshape(2, 2, 1, 2), n, axis=2)
    return Pairs(6.25, xy, np.zeros((2, 2, n), bool))


def travel(p, v, seconds):
    """A ball let go in the cage, one place a picture."""
    P, V, N = flight.let_go(np.array([p], float), np.array([v], float), seconds)
    k = np.arange(0, P.shape[1], round(1 / FPS / flight.STEP_S))
    return P[0, k], N[0, k]


def seen(pos, noise=0.7, hide=()):
    uv = CAM.project(pos) + np.random.default_rng(1).normal(0, noise, (len(pos), 2))
    f = np.arange(len(pos))
    ok = (uv[:, 0] > 0) & (uv[:, 0] < 1920) & (uv[:, 1] > 0) & (uv[:, 1] < 1080)
    for a, b in hide:
        ok &= (f < a) | (f >= b)
    return np.c_[f, uv, np.ones(len(f))][ok]


def far_off(got, pos, only=None):
    p = got.p[: len(pos)]
    ok = np.isfinite(p[:, 0]) & (True if only is None else only[: len(pos)])
    return ok.mean(), np.linalg.norm(p[ok] - pos[: len(p)][ok], axis=1)


def test_the_camera_of_these_tests_sees_the_court():
    uv = CAM.project([[5, 10, 0], [5, 20, 0], [5, 4, 0]])
    assert ((uv > 0) & (uv < [1920, 1080])).all() and uv[1, 1] < uv[0, 1] < uv[2, 1]


def test_the_floor_and_the_glass_are_understood():
    # over the net, on the floor of the far end, on the glass, and back
    pos, n = travel((3.0, 4.0, 1.2), (2.0, 14.0, 4.5), 1.7)
    assert n[-1].tolist() == [1, 1, 0]
    got = flight.follow(seen(pos), FPS, CAM, people(), 0, 1.7)
    known, off = far_off(got, pos)
    assert known > 0.85 and np.median(off) < 0.6
    assert [k.kind for k in got.touches][:2] == ["floor", "glass"]


def test_the_ball_under_the_camera_is_worked_out():
    """Floor, then the near glass, out of the picture: it comes back where it should."""
    pos, n = travel((5.0, 14.0, 2.0), (0.6, -14.5, 0.5), 1.6)
    c = seen(pos, hide=[(26, 34)])
    away = np.setdiff1d(np.arange(int(c[0, 0]), int(c[-1, 0])), c[:, 0])
    assert len(away) >= 5 and n[-1, 1] == 1
    got = flight.follow(c, FPS, CAM, people(), 0, 1.6)
    assert got.breaks == 0 and np.isfinite(got.p[away.astype(int), 0]).all() and not got.seen[away.astype(int)].any()
    assert "glass" in [k.kind for k in got.touches] and "hit" not in [k.kind for k in got.touches]
    assert np.linalg.norm(got.p[away.astype(int)] - pos[away.astype(int)], axis=1).max() < 1.2


def off_the_glass():
    """A ball sent at the glass behind the player, over the camera and into the far end: what is seen, when it was hit
    and when the glass was."""
    come, _ = travel((6.0, 12.0, 1.8), (0.8, -9.5, 1.5), 1.0)
    back, n = travel((*come[-1, :2], 1.0), (0.3, -17.0, 9.0), 1.5)
    pos = np.r_[come, back[1:]]
    hit = len(come) - 1
    glass = hit + int(np.flatnonzero(n[:, 1] > 0)[0])
    pr = people()
    pr.xy[0, 1] = come[-1, :2] + [0.4, 0.0]
    return seen(pos, hide=[(hit - 6, glass + 17)]), pos, pr, hit / FPS, glass / FPS


def test_a_shot_off_one_s_own_glass():
    c, pos, pr, hit, glass = off_the_glass()
    end = len(pos) / FPS
    got = flight.follow(c, FPS, CAM, pr, 0, end, np.array([glass]), None, np.array([glass]))
    first = next(i for i, k in enumerate(got.touches) if k.kind == "hit")
    after = got.touches[first:]
    assert got.breaks == 0 and [k.kind for k in after][:2] == ["hit", "glass"]
    assert after[0].slot[0] == 0 and after[0].t == pytest.approx(hit, abs=0.2)
    assert after[1].t == pytest.approx(glass, abs=0.05) and after[1].p[1] < 0.2
    known, off = far_off(got, pos)
    assert known > 0.95 and off.max() < 2.5


def test_no_shot_off_the_glass_when_it_is_not_heard():
    c, pos, pr, _, glass = off_the_glass()
    got = flight.follow(c, FPS, CAM, pr, 0, len(pos) / FPS, np.array([glass]), None, np.zeros(0))
    kinds = [k.kind for k in got.touches]
    assert ("hit", "glass") not in set(zip(kinds, kinds[1:]))


def test_only_a_loud_thud_is_the_glass():
    heard = np.array([[1.0, 0.9, -20.0], [2.0, 0.9, -18.0], [3.0, 0.8, -21.0], [4.0, 0.7, 20.0]])
    assert thuds(heard).tolist() == [4.0]
    assert not len(thuds(np.zeros((0, 3))))


def test_a_lob_over_the_top_of_the_picture():
    pos, _ = travel((3.0, 3.5, 1.0), (1.3, 6.0, 9.5), 1.9)
    c = seen(pos, hide=[(8, 34)])
    away = np.setdiff1d(np.arange(int(c[0, 0]), int(c[-1, 0])), c[:, 0]).astype(int)
    assert len(away) >= 8
    got = flight.follow(c, FPS, CAM, people(), 0, 1.9)
    assert got.breaks == 0 and np.isfinite(got.p[away, 0]).all()
    assert np.median(np.linalg.norm(got.p[away] - pos[away], axis=1)) < 1.0


def test_the_ball_of_the_next_court_is_left_out():
    pos, _ = travel((3.0, 4.0, 1.2), (2.0, 14.0, 4.5), 1.7)
    ours = seen(pos)
    t = np.arange(12, 40) / FPS
    other = np.c_[-7 + 0 * t, 9 + 8 * (t - t[0]), 1 + 5 * (t - t[0]) - 4.9 * (t - t[0]) ** 2]
    uv = CAM.project(other)
    got = flight.follow(np.r_[ours, np.c_[np.arange(12, 40), uv, np.ones(28)]], FPS, CAM, people(), 0, 1.7)
    known, off = far_off(got, pos)
    assert known > 0.85 and np.median(off) < 0.6


def test_no_ball_no_path():
    assert np.isnan(flight.follow(np.zeros((0, 4)), FPS, CAM, people(), 0, 10).p).all()


def test_a_lying_ball_is_not_in_play():
    c = np.array([[f, 900 + (f % 2), 700, 0.9] for f in range(0, 700)], float)
    assert np.isnan(flight.follow(c, FPS, CAM, people(), 0, 28).p).all()


def test_the_sound_track_s_delay():
    p = np.array([5.0, 10.0, 1.0])
    path = flight.Ball(None, None, None, [flight.Touch(0.8 * k, "hit", p) for k in range(30)])
    way = np.linalg.norm(p - CAM.centre) / flight.SOUND
    heard = np.array([k.t + way + 0.12 for k in path.touches])
    assert flight.sound_lag([path], heard, FPS, CAM) == pytest.approx(0.12, abs=0.03)
    assert flight.sound_lag([path], np.zeros(0), FPS, CAM) == 0.0


def body(x, y, tall=1.75):
    """Rows of the detector for somebody standing at (x, y), cut by the edges of the picture."""
    z = [1.6] * 5 + [1.4] * 2 + [1.1] * 2 + [0.9] * 2 + [0.92] * 2 + [0.5] * 2 + [0.08] * 2
    k = CAM.project([[x, y, h] for h in z])
    inside = (k[:, 0] > 0) & (k[:, 0] < 1920) & (k[:, 1] > 0) & (k[:, 1] < 1080)
    all_ = CAM.project([[x, y, 0], [x, y, tall]])
    pts = np.r_[k, all_]
    x0, x1 = np.clip([pts[:, 0].min() - 40, pts[:, 0].max() + 40], 0, 1920)
    y0, y1 = np.clip([pts[:, 1].min(), pts[:, 1].max()], 0, 1080)
    k = np.where(inside[:, None], k, [[1919, 1079]])
    return np.r_[0, 0, 0.9, x0, y0, x1, y1, np.c_[k, np.where(inside, 0.9, 0.1)].ravel()]


def test_a_player_whose_feet_are_out_of_the_picture_is_placed_from_the_body():
    low = [
        y
        for y in np.arange(0.3, 4, 0.1)
        if CAM.project([[5, y, 0]])[0, 1] > 1100 > 1000 > CAM.project([[5, y, 1.4]])[0, 1]
    ]
    assert low
    y = low[len(low) // 2]
    got = placed(Bodies(6.25, 1, body(5.0, y)[None]), CAM).rows
    assert len(got) == 1 and got[0, 8] == 0
    assert np.hypot(got[0, 1] - 5.0, got[0, 2] - y) < 0.35


def test_nobody_is_out_of_the_cage_but_by_the_doors():
    xy = np.array([[-0.5, 3.0], [10.6, 18.0], [5.0, -0.4], [10.9, 10.4], [np.nan, np.nan]])
    _in_the_cage(xy)
    assert xy[0, 0] > 0 and xy[1, 0] < 10 and xy[2, 1] > 0
    assert xy[3, 0] == pytest.approx(10.9) and np.isnan(xy[4]).all()


def test_the_blind_part_is_deeper_in_the_corners():
    xs, y = _blind(CAM)
    assert y[0] > y[len(y) // 2] and y[-1] > y[len(y) // 2]


def shaking(t, x=5.0, n=120):
    """The net's mesh: still, then shaken around x from t on."""
    m = np.zeros((n, 27), np.float32)
    k = int(t * FPS)
    m[k : k + 12, np.abs(0.45 + 0.35 * np.arange(27) - x) < 2] = 20
    return m


def test_a_ball_in_the_net_stays_on_its_side():
    """Six pictures of the ball, then the net shakes: it falls there, whatever its path would have been."""
    free, _ = travel((6.5, 5.0, 1.0), (-2.5, 17.0, 0.6), 0.28)
    c = seen(free)
    nets = flight.net_hits(shaking(0.30), FPS)
    assert len(nets) == 1 and abs(nets[0, 0] - 0.30) < 0.06 and abs(nets[0, 1] - 5) < 0.8
    got = flight.follow(c, FPS, CAM, people(), 0, 1.5, nets=nets)
    assert "net" in [k.kind for k in got.touches]
    after = got.p[int(0.4 * FPS) :]
    after = after[np.isfinite(after[:, 0])]
    assert len(after) and (after[:, 1] < 10).all() and after[-1, 2] < 0.3
    # the same ball and a net that did not move: it went over
    got = flight.follow(c, FPS, CAM, people(), 0, 1.5, nets=np.zeros((0, 3)))
    assert "net" not in [k.kind for k in got.touches] and np.nanmax(got.p[:, 1]) > 12


def test_a_ball_may_bounce_before_the_net_and_be_seen_in_it():
    """A return hit down on its own side, then into the net, which holds the ball in sight for a few pictures."""
    P, _, N = flight.let_go(np.array([[2.0, 14.2, 0.75]]), np.array([[4.0, -11.0, -1.0]]), 1.0)
    k = np.arange(0, P.shape[1], round(1 / FPS / flight.STEP_S))
    net = int(np.flatnonzero(N[0, k, 2])[0])
    assert N[0, k[net], 0] == 1
    pos = P[0, k][:net]
    held = pos[-1] + np.c_[0.05 * np.arange(1, 4), np.zeros(3), np.zeros(3)]
    c = seen(np.r_[pos, held], noise=0.4)
    shake = np.array([[(net + 1) / FPS, pos[-1, 0], 20.0]])
    got = flight.follow(c, FPS, CAM, people(), 0, 1.0, None, shake)
    assert [k.kind for k in got.touches][:2] == ["floor", "net"]
    assert np.nanmin(got.p[:, 1]) > 9.8


def test_a_soft_ball_in_the_net_is_told_by_the_ball_rolling_away():
    """The net hardly stirs, behind a player: not enough alone. The ball seen rolling at its foot says it."""
    free, _ = travel((6.5, 5.0, 1.0), (-2.5, 17.0, 0.6), 0.28)
    k = np.arange(20.0)
    roll = np.c_[5.4 + 0.02 * k, 9.5 - 0.05 * k, np.full(20, flight.RADIUS)]
    moves = np.zeros((60, 27), np.float32)
    moves[8:20, 13:15] = 12  # less than a metre
    nets = flight.net_hits(moves, FPS)
    assert len(nets) == 1 and nets[0, 2] < flight.NET_MAY
    rolling = seen(roll)
    rolling[:, 0] += 18
    got = flight.follow(np.r_[seen(free), rolling], FPS, CAM, people(), 0, 1.6, nets=nets)
    assert [q.kind for q in got.touches if q.t > 0.28] == ["net", "floor"]
    after = got.p[int(0.4 * FPS) :]
    after = after[np.isfinite(after[:, 0])]
    assert (after[:, 1] < 10).all() and np.abs(got.p[30] - roll[12]).max() < 0.3
    got = flight.follow(seen(free), FPS, CAM, people(), 0, 1.6, nets=nets)
    assert "net" not in [q.kind for q in got.touches]


def test_a_player_in_front_of_the_net_is_not_a_ball_in_it():
    m = np.zeros((120, 27), np.float32)
    for k in range(20, 100):
        m[k, k // 5 : k // 5 + 3] = 25  # a metre wide, walking
    nets = flight.net_hits(m, FPS)
    assert (nets[:, 2] < flight.NET_MAY).all() and len(flight._rolled(CAM, [], nets, FPS)[0]) == 0


def test_the_rules_of_a_good_ball():
    # sent by the near pair: down on the far floor, then on the glass
    P, _, N = flight.let_go(np.array([[3.0, 4.0, 1.2]]), np.array([[2.0, 14.0, 4.5]]), 1.7)
    s = flight.rules(P, N)[0]
    assert s[0, 0] == 0 and s[-1, 0] == 1
    # straight on the glass: out; and it stays out
    P, _, N = flight.let_go(np.array([[3.0, 8.0, 2.0]]), np.array([[0.0, 22.0, 2.5]]), 1.5)
    s = flight.rules(P, N)[0]
    assert N[0, -1, 1] >= 1 and s[-1, 0] == flight.OUT
    # the same way, sent by the far pair, touches its own glass: nothing wrong
    first = int(np.argmax(N[0, :, 1] > 0))
    assert s[first, 2] == 2


def test_a_way_unseen_is_worked_out_again_from_where_it_was_hit():
    """The speed was misjudged, and led straight to the glass: played on, so it came down on the floor first."""
    p, true = np.array([3.0, 5.0, 1.5]), np.array([1.0, 12.5, 4.6])
    P, _, N = flight.let_go(p[None], true[None], 1.5)
    k = int(round(1.4 / flight.STEP_S))
    assert flight.rules(P, N)[0, k, 0] == 1
    wrong = true + [0.4, 2.2, 0.9]
    v = flight.again(p, wrong, 1.4, P[0, k], 0, True, True)
    assert v is not None
    Q, _, M = flight.let_go(p[None], v[None], 1.4)
    assert np.linalg.norm(Q[0, -1] - P[0, k]) < 0.6 and flight.rules(Q, M)[0, -1, 0] == 1


def test_a_ball_flying_by_the_camera_is_one_track():
    f = np.arange(8.0)
    c = np.c_[f, 1150 + 30 * f, 100 + 130 * f, np.ones(8)]
    assert [len(t) for t in flight.tracks(c, FPS)] == [8]
