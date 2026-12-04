"""Render one recorded CartPole episode as an H.264 video.

Usage: python render_cartpole.py rollout.csv rollout.mp4 --title "Before training"
Requires Pillow and FFmpeg with libx264. CSV theta is in radians from upright,
positive to the right. The action in each row is for the following time step.
"""
import argparse
import bisect
import csv
import math
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H, SS = 880, 516, 2
FPS = 25
NAVY, BLUE, ORANGE = "#243845", "#176A86", "#A74717"
MUTED, GRID, PALE = "#586B75", "#CDD7DA", "#E7F1F4"
ANGLE_LIMIT, TRACK_LIMIT = 12, 2.4


class Canvas:
    def __init__(self):
        self.im = Image.new("RGB", (W * SS, H * SS), "white")
        self.d = ImageDraw.Draw(self.im)

    def line(self, points, fill, width=1):
        self.d.line([(round(x*SS), round(y*SS)) for x,y in points], fill=fill, width=round(width*SS))

    def shape(self, method, box, **kwargs):
        getattr(self.d, method)(tuple(round(z*SS) for z in box), **kwargs)

    def text(self, x, y, label, size, fill=NAVY, anchor="lm", bold=False):
        self.d.text((round(x*SS), round(y*SS)), label, font=fonts[size, bold], fill=fill, anchor=anchor)


def get_font(size, bold):
    filename = "Arial Bold.ttf" if bold else "Arial.ttf"
    alternatives = ("/System/Library/Fonts/Supplemental/" + filename,
                    "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    for path in alternatives:
        try:
            return ImageFont.truetype(path, size=size*SS)
        except OSError:
            continue
    raise RuntimeError("Rendering needs Arial or DejaVu Sans.")


fonts = {(size, bold): get_font(size, bold) for size in (15,16,17,18,20,21,23,25,29,32) for bold in (False,True)}


def read_episode(path):
    with path.open(newline="") as src:
        rows = list(csv.DictReader(src))
    t = [float(row["time"]) for row in rows]
    x = [float(row["x"]) for row in rows]
    theta = [float(row["theta"]) for row in rows]
    action = [float(row["action"]) if row["action"] not in ("","NA","NaN") else None for row in rows]
    if len(t) < 2 or t[0] != 0 or any(b <= a for a,b in zip(t,t[1:])):
        raise ValueError("An episode must start at t=0 and have increasing sample times.")
    if any(a not in (-1,1) for a in action[:-1]):
        raise ValueError("Expected actions -1 (left) or +1 (right).")
    return t, x, theta, action


def conclusion(x, deg, duration, horizon):
    if abs(deg) > ANGLE_LIMIT - 1e-7:
        return "Pole crossed the angle limit", ORANGE
    if abs(x) > TRACK_LIMIT - 1e-7:
        return "Cart crossed the track limit", ORANGE
    if duration >= horizon - 1e-6:
        return "Balanced for the full episode", BLUE
    return "Episode ended", NAVY


def dashed_horizontal(c, x0, x1, y, color, dash=5):
    for x in range(x0, x1, dash*2):
        c.line([(x, y), (min(x+dash, x1), y)], color)


def draw(c, data, clock, terminal, waiting, title, horizon, speed):
    t, xs, theta, actions = data
    k = min(len(t)-2, max(0, bisect.bisect_right(t, clock)-1))
    frac = min(1, max(0, (clock-t[k])/(t[k+1]-t[k])))
    x = xs[k] + frac*(xs[k+1]-xs[k])
    rad = theta[k] + frac*(theta[k+1]-theta[k])
    deg = math.degrees(rad)
    c.text(32, 31, title, 29, bold=True)
    c.text(W-32, 31, f"{clock:.2f} s", 25, anchor="rm", bold=True)
    c.line([(32,60),(W-32,60)], GRID)
    if waiting:
        subtitle, color = "Starting position", MUTED
    elif terminal:
        subtitle, color = conclusion(x, deg, clock, horizon)
    else:
        subtitle, color = ("Push right" if actions[k] == 1 else "Push left"), ORANGE
    c.text(32, 83, subtitle, 20, color, bold=True)
    if speed != 1:
        c.text(W-32, 83, f"{speed:g}× speed", 18, MUTED, anchor="rm")

    px = lambda meters: W/2 + meters*143
    cx = px(x)
    pivot_y, rod, track_y = 259, 147, 286
    for y in range(pivot_y - rod, pivot_y-15, 10):
        c.line([(cx, y),(cx, y+4)], "#A3B3B8", 1.2)
    c.line([(38,track_y),(W-38,track_y)], MUTED, 2)
    for meters, label in ((-TRACK_LIMIT,"−2.4 m"),(0,"0 m"),(TRACK_LIMIT,"+2.4 m")):
        at = px(meters)
        c.line([(at,track_y+2),(at,track_y+12)], ORANGE if meters else MUTED, 2)
        c.text(at, track_y+28, label, 17, MUTED, anchor="mm")
    c.shape("rounded_rectangle", (cx-34, pivot_y-5, cx+34, pivot_y+13),
            radius=4*SS, fill=NAVY)
    for dx in (-21,21):
        c.shape("ellipse", (cx+dx-7, track_y-15, cx+dx+7, track_y-1), fill=NAVY)
    tip = (cx + rod*math.sin(rad), pivot_y-rod*math.cos(rad))
    c.line([(cx,pivot_y),tip], BLUE, 8)
    c.shape("ellipse", (tip[0]-5,tip[1]-5,tip[0]+5,tip[1]+5), fill=BLUE)
    c.shape("ellipse", (cx-5, pivot_y-5, cx+5,pivot_y+5), fill="white", outline=NAVY, width=2*SS)
    if not terminal and not waiting:
        direction = actions[k]
        a, b, yy = cx+direction*39, cx+direction*92, pivot_y+4
        c.line([(a, yy),(b-direction*5, yy)], ORANGE, 3)
        coords = [(b,yy),(b-direction*12,yy-7),(b-direction*12,yy+7)]
        c.d.polygon([(round(xx*SS),round(yy0*SS)) for xx,yy0 in coords], fill=ORANGE)

    c.line([(32,343),(W-32,343)], GRID)
    c.text(32, 363, "Pole angle", 18, bold=True)
    c.text(W-32,363, f"{deg:+.1f}°", 18, BLUE, anchor="rm", bold=True)
    left,right,mid,half = 90, W-40, 432, 33
    tx = lambda sec: left + sec/horizon*(right-left)
    ay = lambda ang: mid - ang/ANGLE_LIMIT*half
    for ang,label in ((ANGLE_LIMIT,"+12°"),(0,"0°"),(-ANGLE_LIMIT,"−12°")):
        y = ay(ang)
        c.text(left-10,y,label,16,MUTED,anchor="rm")
        if ang:
            dashed_horizontal(c,left,right,y,"#C29177")
        else:
            c.line([(left,y),(right,y)],GRID)
    trace = [(tx(tt),ay(math.degrees(th))) for tt,th in zip(t[:k+1],theta[:k+1])]
    current = (tx(clock),ay(deg))
    c.line(trace+[current],BLUE,2.4)
    c.shape("ellipse", (current[0]-3.8,current[1]-3.8,current[0]+3.8,current[1]+3.8), fill=BLUE)
    for time_tick in (0,horizon/2,horizon):
        c.text(tx(time_tick),488,f"{time_tick:g} s", 16,MUTED,anchor="mm")


def render(args):
    data = read_episode(args.csv)
    duration = data[0][-1]
    if args.horizon < duration - 1e-6 or args.speed <= 0:
        raise ValueError("The horizon must cover all samples and speed must be positive.")
    encoder = shutil.which("ffmpeg")
    if not encoder:
        raise RuntimeError("ffmpeg must be on PATH.")
    command = [encoder, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
               "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.output)]
    run_frames = math.ceil(duration * FPS / args.speed)
    frames = [("start", 0, 12)]
    frames.extend(("active", i*args.speed/FPS, 1) for i in range(run_frames))
    frames.append(("end", duration, 35))
    with subprocess.Popen(command, stdin=subprocess.PIPE) as pipe:
        for stage, clock, repeats in frames:
            canvas = Canvas()
            draw(canvas, data, clock, stage=="end", stage=="start", args.title,args.horizon,args.speed)
            frame = canvas.im.resize((W,H),Image.Resampling.LANCZOS)
            if stage == "start" and args.poster:
                frame.save(args.poster)
            raw = frame.tobytes()
            for _ in range(repeats):
                pipe.stdin.write(raw)
        pipe.stdin.close()
        if pipe.wait() != 0:
            raise RuntimeError("Encoding failed.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("csv",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--title",required=True)
    cli.add_argument("--horizon",type=float,default=10)
    cli.add_argument("--speed",type=float,default=1)
    cli.add_argument("--poster",type=Path)
    render(cli.parse_args())
