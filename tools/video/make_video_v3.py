# Copyright 2026 Priyanshu Yadav
# SPDX-License-Identifier: Apache-2.0
"""Modo demo video for LinkedIn: 1080x1080, 30 fps."""
import os, sys, subprocess
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, "/home/claude/video")
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageSequence
from rollouts import run, render_pose, KIT
from benchmarks.world_model_api import ModoWorldModelV0

W = H = 1080; FPS = 30
BG = (15, 20, 32); FG = (238, 240, 245); MUTED = (150, 160, 180); ACC = (255, 150, 60); GOOD = (90, 200, 140); BAD = (240, 90, 80)
B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"; R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
f = lambda p, s: ImageFont.truetype(p, s)
OUT = "/home/claude/video/modo_demo_v3_silent.mp4"
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                       "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)


def canvas():
    return Image.new("RGB", (W, H), BG)


def text_c(d, y, s, font, fill=FG):
    w = d.textlength(s, font=font); d.text(((W - w) / 2, y), s, font=font, fill=fill)


def brand(d):
    d.text((48, 40), "MODO", font=f(B, 30), fill=ACC)
    d.text((W - 48 - d.textlength("github.com/CLICKPCLICK/modo-sim", font=f(R, 22)), 46), "github.com/CLICKPCLICK/modo-sim", font=f(R, 22), fill=MUTED)


def emit(img, n=1):
    b = np.asarray(img, np.uint8).tobytes()
    for _ in range(n): ff.stdin.write(b)


def fade_card(lines, secs, sub=None):
    n = int(secs * FPS)
    for k in range(n):
        a = min(1, k / 8)
        im = canvas(); d = ImageDraw.Draw(im); brand(d)
        y = 400 - 40 * len(lines)
        for s, size, col in lines:
            c = tuple(int(BG[i] + (col[i] - BG[i]) * a) for i in range(3))
            text_c(d, y, s, f(B, size), c); y += int(size * 1.35)
        if sub:
            text_c(d, y + 30, sub, f(R, 30), tuple(int(BG[i] + (MUTED[i] - BG[i]) * a) for i in range(3)))
        emit(im)


def side_by_side(r, title, verdict, col, secs=0):
    env = r["env"]; n = len(r["err"])
    for t in range(n):
        im = canvas(); d = ImageDraw.Draw(im); brand(d)
        text_c(d, 120, title, f(B, 44))
        L = Image.fromarray(r["hi"][t]); Rr = Image.fromarray(render_pose(env, r["imag"][t]))
        im.paste(L, (40, 260)); im.paste(Rr, (560, 260))
        d.text((40, 215), "Physics (MuJoCo)", font=f(B, 30), fill=FG)
        d.text((560, 215), "Inside the world model", font=f(B, 30), fill=ACC)
        e = r["err"][t]
        text_c(d, 790, f"Same policy, same actions.  T-block gap: {e:4.1f} cm", f(B, 34), GOOD if e < 2 else (ACC if e < 5 else BAD))
        text_c(d, 860, verdict, f(R, 30), col)
        text_c(d, 960, "World Model v0, trained on random play; scripted expert policy", f(R, 22), MUTED)
        emit(im, 1)
    emit(im, max(int(1.2 * FPS), int(secs * FPS) - n))


def tasks_clip(secs):
    g = Image.open("/home/claude/modo-sim/docs/assets/modo_three_tasks.gif")
    fr = [fr.convert("RGB") for fr in ImageSequence.Iterator(g)]
    n = int(secs * FPS)
    for k in range(n):
        im = canvas(); d = ImageDraw.Draw(im); brand(d)
        text_c(d, 150, "Three pushing tasks", f(B, 50))
        text_c(d, 220, "Push-T  ·  Push-L  ·  Push-T with posts", f(R, 32), MUTED)
        x = fr[(k * len(fr)) // n]; x = x.resize((1000, int(1000 * x.height / x.width)), Image.LANCZOS)
        im.paste(x, ((W - x.width) // 2, 330)); emit(im)


def finding(num, big, line1, line2, secs=3.4, col=ACC):
    n = int(secs * FPS)
    for k in range(n):
        a = min(1, k / 8)
        im = canvas(); d = ImageDraw.Draw(im); brand(d)
        text_c(d, 200, f"Finding {num}", f(B, 36), MUTED)
        c = tuple(int(BG[i] + (col[i] - BG[i]) * a) for i in range(3))
        text_c(d, 360, big, f(B, 92), c)
        text_c(d, 560, line1, f(B, 40))
        text_c(d, 630, line2, f(R, 34), MUTED)
        emit(im)


def real_panel(secs):
    z = np.load("/home/claude/video/real_panel.npz")
    imgs = [z["real"], z["twin"], z["arm"]]; labels = ["Real camera", "Simulated twin", "Twin + real arm"]
    for k in range(int(secs * FPS)):
        im = canvas(); d = ImageDraw.Draw(im); brand(d)
        text_c(d, 150, "On real robot data", f(B, 50))
        text_c(d, 220, "LeRobot Push-T, held-out episodes", f(R, 32), MUTED)
        for j, (a, lab) in enumerate(zip(imgs, labels)):
            p = Image.fromarray(a).resize((330, 248), Image.LANCZOS)
            im.paste(p, (30 + j * 345, 340)); d.text((30 + j * 345, 600), lab, font=f(B, 28), fill=FG)
        text_c(d, 720, "A pose network trained only on twin images", f(B, 36))
        text_c(d, 780, "reads the real block to 0.77 cm,", f(R, 34), MUTED)
        text_c(d, 830, "and to 1.42 cm when the arm partly hides it", f(R, 34), MUTED)
        emit(im)



import json
D = json.load(open("/home/claude/video/kokoro/durations.json"))
def dur(k, base): return max(base, D[k] + 0.7)
wm = ModoWorldModelV0(KIT)
starts = {}; t = 0.0
def mark(k, secs):
    global t; starts[k] = t; t += secs
d = dur("s1", 3.2); mark("s1", d); fade_card([("Does your world model", 64, FG), ("rank robot policies", 64, FG), ("like physics would?", 64, ACC)], d, "Modo: an open benchmark that checks, with exact physics")
d = dur("s2", 3.4); mark("s2", d); fade_card([("Same policy. Same start.", 58, FG), ("Once in physics,", 58, FG), ("once inside a learned world model.", 52, ACC)], d)
r = run(3, wm, render=True); d = max(dur("s3", 0), (len(r["err"]) + 36) / FPS); mark("s3", d); side_by_side(r, "When the world model gets it right", "The two worlds agree", GOOD, d)
r = run(6, wm, render=True); d = max(dur("s4", 0), (len(r["err"]) + 36) / FPS); mark("s4", d); side_by_side(r, "When it drifts", "The model loses the block: its score is quietly wrong", BAD, d)
d = dur("s5", 3.5); mark("s5", d); tasks_clip(d)
d = dur("s6", 3.4); mark("s6", d); finding(1, "0.98 ± 0.01", "Policy ranking vs physics (Spearman)", "larger world model + 20% expert data", d, GOOD)
d = dur("s7", 3.4); mark("s7", d); finding(2, "0.61 – 0.81", "Ranking with fixed posts in the way", "physics oracle: 0.92 – 0.93", d, ACC)
d = dur("s8", 3.4); mark("s8", d); finding(3, "AUROC 0.51 – 0.56", "Ensembles miss shifted physics", "error grows ~4x on a slippery table", d, BAD)
d = dur("s9", 4.2); mark("s9", d); real_panel(d)
d = dur("s10", 3.6); mark("s10", d); fade_card([("Plug in your world model", 60, ACC), ("reset() + step()  →  fidelity score", 42, FG), ("pip install modo-sim", 42, FG)], d, "github.com/CLICKPCLICK/modo-sim  ·  collaborations welcome")
ff.stdin.close(); ff.wait()
json.dump(starts, open("/home/claude/video/kokoro/starts.json", "w"))
print("done", t)
