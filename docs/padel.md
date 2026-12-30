# Padel: tactical mistakes from one camera

First version. It finds where the two pairs stand during each rally and points at the moments when a pair is badly
placed, and shows the rally in 3D, ball included. It does not count points, judge glass bounces, name players or
recognise shots.

## Run it

```bash
cd backend
python -m nitomatch.sports.padel ../data/padel/part1.mp4 --offsets 600 --lang fr --out ../data/padel/report/report.html
```

The video's folder must hold `marks.json`: the pixel positions of known court marks, for one fixed camera
(`court.py`, `MARKS` lists them). The camera, lens distortion included, is fitted to them and kept in `camera.json`.
Detections are cached beside each video (`.bodies.npz`, `.balls.npz`, `.sound.npz`); delete them to detect again.
Detection takes about as long as the video lasts on an Apple laptop. Needs `models/wasb-tennis` and `yolo11m-pose.pt`.

## How it works

1. People (6.25 pictures a second) are placed on the court from their feet, in metres; two per end, without identity.
   Feet out of the picture: from the head, shoulders and hips. Nothing visible: in the part of the cage the camera
   does not see (up to 3 m from the glass in the near corners), marked as guessed. Nobody is put outside the walls.
2. Rallies are decoded from the moving ball, the sound of hits and the serve's set-up (`rallies.py`). Then the ball is
   followed 9 s further on both sides, and its story sets the limits (`limits.py`): from the serve, even unseen, until
   the ball is dead (net, second bounce, glass before the floor). Mistakes are only looked for in between.
3. Nine rules on positions read each rally (`tactics.py`). Thresholds and texts are in `knowledge/padel/tactics.yaml`.
4. The ball (`detect.ball`, `flight.py`). WASB's tennis network only knows small balls: it also gets the picture shrunk,
   or it misses the big ball by the near glass. Then the rally is read as a player would: after each flight seen, the
   ball is let go in a simulated cage (floor, glass, net, gravity, drag), out of the picture too. The next flight must
   be that ball come back, or one hit by a player who could reach it; the best whole story wins. A ball of the next
   court explains nothing and is left out. What is worked out and not seen is drawn dashed.
   - The players are the umpires: if they play on, the ball was good. So it came down on the hitter's side once at most,
     and on the floor before any glass or fence. A way unseen is worked out again from both ends, where the ball was lost
     and where it was hit next, with that rule.
   - The net (`detect.net_moves`) does not change at all from a picture to the next, until a ball hits it. When it
     shakes, the ball stops there and falls, and the rally ends unless it is played again; when it does not, the ball
     went over. A soft ball, or one behind a player, hardly stirs it: it only counts if a ball is then seen rolling away
     from there. It may bounce on its own side just before. A ball on the floor is drawn where it is seen.
   - A shot sent hard at one's own glass goes back over the net, often out of the picture all along (`off_own_glass`).
     Only the camera's end has it, and only when a thud is heard, 18 dB over the usual sound in the low notes: the glass
     is under the microphone. That time sets the way back.
5. The report shows each rally with a 3D scene. Who lost the point is one click by the viewer, never guessed.

## Measured, on one match (1080p, 25 fps, wide lens behind the glass)

References were annotated by eye on about one picture a second, so their limits are good to about a second.
A rally counts as found when it overlaps the reference by more than half (intersection over union).

| Extract | Used for | Found | Extra |
|---|---|---|---|
| 3600 s | tuning | 7 / 9 | 1 |
| 900 s | tuning | 7 / 7 | 3 |
| 600 s | tuning, since the limits come from the ball | 7 / 8 | 3 |

No extract is left to check on: the limits were compared with all three. Two rallies at 3600 s (+159 and +174 s) are
not found at all. On the 22 others, the median error is 0.4 s for the start (0.6 before the ball set the limits) and
0.8 s for the end (1.8 before). None starts more than 1.5 s late (2 before); 3 end more than 1.5 s early (10 before).
A serve that nobody returns may be left out: with no hit found, the rally is dropped.

- Court marks: median error 2.4 px; positions within about 0.1 m near the camera, up to 0.5 m at the far end.
- Players cut by the picture: 0.20 to 0.35 m (median) between the body and the feet, on 4900 near players seen whole.
- Ball: known during 95 % of rally time, seen for 55 % and worked out for the rest; 10 unexplained losses in 39 rallies.
  Checked by eye on two rallies only. At 3600 s + 79 to 99 s, the rally the engine was tuned on: 16 of 17 hits found, by
  the right pair, within 0.35 s, and 2 too many. At 3900 s + 163 to 172 s: the 7 hits after the serve agreed with the
  pictures before the net and the rules were added, but no list was written down before seeing the engine's answer, so
  this is not a blind test. Rallies annotated blind are still to be made.
  65 % of the 201 hits fall on a sudden sound (7 % by chance), but the engine favours hits that are heard, so this is
  only partly a check. Depth has no 3D reference on real video; on simulated balls the median error is under 0.6 m
  when seen (`test_padel_flight.py`).
- Ball in the net: 12 found, all right on the pictures, and since then one more by the ball rolling away (600 s + 9.3 s),
  the only one of 78 small stirs to be kept. One more, told by the viewer, bounced on its own side just before the net
  (900 s + 293.4 s). At least one is missed (900 s + 236.9 s: the ball was not seen
  just before). The thresholds were set on these same extracts.
- Shots off one's own glass: one found (900 s + 141.5 s, thud at +41 dB), told by the viewer. Two false ones, at +11 and
  +13 dB, went away with the thud; the other rallies did not change. One example sets no threshold: more are needed.
- Rules: none of the 162 ways between two hits by opposite pairs breaks them. That is by construction, not a check.
- Mistakes (before the players' and ball's rework, 44 then, 47 now): 23 were looked at on one picture each (every rule but `no_mans_land` and `too_close`).
  16 are in play with visible players, 5 come after the point was really over, 2 rest on players hidden below the camera.
  This checks positions and timing, not whether a coach would call it a mistake.

## Limits

- Ends of rallies are still the weak spot, so mistakes flagged "at the end" deserve a look first.
- About 5 % of the near players' positions are guessed: nothing of them is visible.
- The ball's depth is the least sure on short flights. A path out of the picture is a likely one, not a measure: do not
  read a bounce as in or out from it. Spin is not known, so a ball that kicks off the glass is guessed less well.
- No rule uses the ball yet or the shot played: a good reason to be there (chasing a lob) is not known.
- `no_mans_land` is the most frequent rule and the least checked. All thresholds are to be settled with a coach.
- One match, one camera. Another court needs its own marks and its own check.
