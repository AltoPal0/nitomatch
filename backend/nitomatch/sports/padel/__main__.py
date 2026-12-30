"""python -m nitomatch.sports.padel video.mp4 [video.mp4 ...] [--offsets 600,900] [--lang fr] [--out report.html]

The folder of the videos holds marks.json (the marks of the court on a picture, docs/padel.md). What was seen is kept
next to each video: run again after editing knowledge/padel/tactics.yaml, it takes about 20 s per 5 minutes of video.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .analyse import analyse, camera_of, seen
from .report import write


def main() -> None:
    ap = argparse.ArgumentParser(prog="padel", description="Tactical mistakes of a padel match, rally by rally")
    ap.add_argument("videos", nargs="+", type=Path)
    ap.add_argument("--offsets", default="", help="seconds at which each video starts in the match, by commas")
    ap.add_argument("--lang", choices=("fr", "en"), default="fr")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    offs = [float(v) for v in a.offsets.split(",") if v] or [0.0] * len(a.videos)
    if len(offs) != len(a.videos):
        ap.error("one offset for each video")
    videos = [v.resolve() for v in a.videos]
    for v in videos:  # the networks one video at a time, the rest side by side
        seen(v, camera_of(v.parent))
    with ProcessPoolExecutor(min(4, len(videos))) as ex:
        res = list(ex.map(analyse, videos, offs))
    out = a.out or a.videos[0].resolve().parent / "report.html"
    write(res, a.videos[0].resolve().parent, out, a.lang)
    print(f"{sum(len(r['rallies']) for r in res)} rallies, report: {out}")


if __name__ == "__main__":
    main()
