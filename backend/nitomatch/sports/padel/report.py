"""The results as one web page: each rally's video with the court from above in step, and its mistakes to click on.

The page opens from the disk, next to `clips/`; nothing is sent anywhere. Who lost each rally is the viewer's to say
in one click (kept in the browser): only then can the page tell whether a mistake goes with lost points.
"""

from __future__ import annotations

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from nitobad.video import ffmpeg_bin

from .tactics import knowledge

BEFORE_S, AFTER_S = 1.0, 1.5


def _clip(src: Path, t0: float, t1: float, dst: Path) -> None:
    if dst.exists():
        return
    part = dst.with_suffix(".part.mp4")
    cmd = [ffmpeg_bin(), "-v", "error", "-y", "-ss", f"{t0:.2f}", "-i", str(src), "-t", f"{t1 - t0:.2f}"]
    cmd += ["-vf", "scale=1280:-2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p"]
    cmd += ["-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(part)]
    subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL)
    part.replace(dst)


def write(results: list[dict], folder: Path, out: Path, lang: str = "fr") -> None:
    clips = out.parent / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    rows, jobs = [], []
    for res in results:
        for r in res["rallies"]:
            a, b = max(0.0, r["t0"] - BEFORE_S), min(res["duration_s"], r["t1"] + AFTER_S)
            name = f"{Path(res['video']).stem}_{a:07.2f}_{b:07.2f}.mp4"
            jobs.append((folder / res["video"], a, b, clips / name))
            rows.append({**r, "clip": f"clips/{name}", "clip_t0": a, "at": res["offset_s"] + r["t0"]})
    with ThreadPoolExecutor(3) as ex:  # the encoder uses several cores already
        list(ex.map(lambda j: _clip(*j), jobs))
    kb = knowledge()
    rules = {
        k: {"title": v["title"][lang], "advice": v["advice"][lang], "weight": v["weight"]}
        for k, v in kb["rules"].items()
    }
    for r in rows:
        for m in r["mistakes"]:
            m["text"] = m["text"][lang]
    data = {"rallies": rows, "rules": rules, "zones": kb["zones"], "lang": lang}
    page = (Path(__file__).parent / "report.html").read_text(encoding="utf-8")
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    out.write_text(page.replace("/*DATA*/null", blob).replace("<html>", f'<html lang="{lang}">'), encoding="utf-8")
