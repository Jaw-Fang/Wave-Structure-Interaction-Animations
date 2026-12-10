"""Oblique (snake) wave generation in a closed basin by segmented paddles (animation).

Produces snake_wavemaker_basin.mp4 (1920x1080, 30 fps, 20 s) and
snake_wavemaker_basin_frame.png in the folder of this script.
With --lang zh the labels are in Traditional Chinese and the files end in _zh
(needs a Traditional Chinese font: Noto Sans CJK TC or Microsoft JhengHei).
With --still only the still frame is written.
Needs numpy, matplotlib and ffmpeg on the PATH.

Book 1 (Fundamental Wave Theory for Ocean Structures), Chapter 13:
time-domain analytical solution for a multi-paddle wavemaker, Eq. (13-52).
Closed rectangular basin 0 < x < lx, 0 < y < ly, depth h, all walls reflecting;
r piston paddles of width b = ly/r on x = 0, started suddenly from rest:
  xi(y,t) = -(s0/2) exp(i Ky y_j) exp(-i w t),  y_j = (j - 1/2) b
The conditions are those of Fig. 13-4 (steady state), here followed in time:
  h = 3 m, T = 2 s (L = 6.22 m), theta = 30 deg (Ky = K sin 30), s0 = 0.2 m,
  (a) b = 2 m (b/L = 0.32): target wave only;
  (b) b = 5 m (b/L = 0.80 > 1/(1 + sin 30) = 0.67): a spurious wave also travels
      at -48 deg, and the two waves form a checkerboard pattern.
Waves leaving toward +y reflect from the side wall y = ly. The series is summed to
m, n = 300; the result agrees with the mode-by-mode solution (Sec. 13.3) to 1e-5 m.
"""
import argparse
import logging
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter

OUT = Path(__file__).resolve().parent
FPS, DURATION, T_END = 30, 20.0, 32.0        # 32 s of basin time in 20 s of video
G = 9.81
LX = LY = 50.0
H, T, S0, THETA = 3.0, 2.0, 0.2, 30.0
WIDTHS = (2.0, 5.0)                          # paddle widths b (m) of panels (a), (b)
M = NX = 300
NG = 251                                     # plotting grid points per side
XI_SCALE = 10.0                              # paddle displacement drawn 10 times larger
VMAX = 0.4

ap = argparse.ArgumentParser()
ap.add_argument("--lang", choices=["en", "zh"], default="en")
ap.add_argument("--still", action="store_true")
ARGS = ap.parse_args()
LANG = ARGS.lang
TXT = {
    "en": dict(title="Oblique wave generation by segmented paddles in a basin (Eq. 13-52)",
               panel="({}) paddle width b = {:g} m, b/L = {:.2f}",
               cond="h = 3 m, T = 2 s, L = 6.22 m, θ = 30°, stroke s₀ = 0.2 m; 50 m × 50 m basin with reflecting walls;\n"
                    "black line at left: paddle positions (displacement × 10), started from rest at t = 0",
               target="target 30°", spur="spurious −48°",
               note_a="target wave only", note_b="spurious wave (b/L > 0.67): checkerboard pattern",
               eta="η (m)", time="t = {:5.1f} s",
               xl="x (m)", yl="y (m)", suffix=""),
    "zh": dict(title="平面水池分段造波板的斜向造波（時間領域解析解，式 13-52）",
               panel="({}) 造波板寬 b = {:g} m，b/L = {:.2f}",
               cond="h = 3 m，T = 2 s，L = 6.22 m，θ = 30°，衝程 s₀ = 0.2 m；50 m × 50 m 水池，四周為反射牆；\n"
                    "左側黑線為造波板位置（位移放大 10 倍），t = 0 由靜止開始造波",
               target="目標波 30°", spur="寄生波 −48°",
               note_a="只有目標波", note_b="寄生波（b/L > 0.67）：棋盤狀波形",
               eta="η (m)", time="t = {:5.1f} s",
               xl="x (m)", yl="y (m)", suffix="_zh"),
}[LANG]

plt.rcParams.update({"font.size": 16, "savefig.bbox": "standard"})
if LANG == "zh":
    plt.rcParams["font.family"] = ["Noto Sans CJK TC", "Microsoft JhengHei", "DejaVu Sans"]


def disp(w, h):
    """dispersion relation w^2 = g K tanh(K h)"""
    kh = w * w * h / G
    for _ in range(200):
        kh = w * w * h / G / np.tanh(kh)
    return kh / h


def kmn(lam, h):
    """(13-37): k_mn^2 = g lambda tanh(lambda h)"""
    return np.sqrt(G * lam * np.tanh(lam * h))


class MultiPaddle:
    """Eq. (13-52); the time-independent coefficient arrays are built once."""

    def __init__(s, x, y, r, Ky):
        s.w = 2 * np.pi / T
        wx = np.arange(NX + 1) * np.pi / LX
        wy = np.arange(M + 1) * np.pi / LY
        j = np.arange(1, r + 1)
        yj = (j - 0.5) * LY / r
        s.S = np.sum(np.exp(1j * Ky * yj))
        wn, wm = wx[1:], wy[1:]
        s.Tm = (np.exp(1j * Ky * yj)[None, :] * (np.sin(np.outer(wm, j) * LY / r)
                                                 - np.sin(np.outer(wm, j - 1) * LY / r))).sum(1)
        s.k0n, s.km0 = kmn(wn, H), kmn(wm, H)
        lam = np.sqrt(wn[None, :] ** 2 + wm[:, None] ** 2)
        s.kmn = kmn(lam, H)
        w = s.w
        s.a = s.S * (s.k0n ** 2 * w * S0 / (2 * G * wn ** 2 * r * LX))
        s.b = s.Tm * (s.km0 ** 2 * w * S0 / (2 * G * wm ** 3 * LX * LY))
        s.c = s.Tm[:, None] * (s.kmn ** 2 * w * S0 / (G * wm[:, None] * LX * LY * lam ** 2))
        s.a0 = H * S0 / (2 * r * LX) * s.S
        s.Cx = np.cos(np.outer(wn, x))            # (NX, nx)
        s.Cy = np.cos(np.outer(y, wm))            # (ny, M)
        s.yj, s.Ky, s.r = yj, Ky, r

    def br(s, k, t):
        w = s.w
        return (np.exp(1j * k * t) / (w + k) + np.exp(-1j * k * t) / (w - k)
                - 2 * w * np.exp(-1j * w * t) / (w ** 2 - k ** 2))

    def eta(s, t):
        e = s.a0 * (1 - np.exp(-1j * s.w * t))
        e = e + ((s.a * s.br(s.k0n, t)) @ s.Cx)[None, :]
        e = e + (s.Cy @ (s.b * s.br(s.km0, t)))[:, None]
        e = e + s.Cy @ (s.c * s.br(s.kmn, t)) @ s.Cx
        return np.real(e)

    def paddle(s, t):
        """paddle displacement Re{xi} at time t, one value per paddle"""
        return np.real(-(S0 / 2) * np.exp(1j * s.Ky * s.yj) * np.exp(-1j * s.w * t))


w = 2 * np.pi / T
K = disp(w, H)
L = 2 * np.pi / K
KY = K * np.sin(np.radians(THETA))
x = np.linspace(0, LX, NG)
y = np.linspace(0, LY, NG)
cases = [MultiPaddle(x, y, int(round(LY / b)), KY) for b in WIDTHS]

fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
fig.text(0.02, 0.975, TXT["title"], fontsize=21, va="top")
fig.text(0.02, 0.915, TXT["cond"], fontsize=14, va="top", color="0.25", linespacing=1.4)
ttxt = fig.text(0.985, 0.975, "", fontsize=21, va="top", ha="right")
axes = [fig.add_axes([0.06, 0.08, 0.38, 0.69]), fig.add_axes([0.50, 0.08, 0.38, 0.69])]
cax = fig.add_axes([0.905, 0.15, 0.012, 0.57])
ims, pads = [], []
xe = np.r_[x - 0.5 * (x[1] - x[0]), x[-1] + 0.5 * (x[1] - x[0])]
ye = np.r_[y - 0.5 * (y[1] - y[0]), y[-1] + 0.5 * (y[1] - y[0])]
for i, (ax, cs, b) in enumerate(zip(axes, cases, WIDTHS)):
    im = ax.pcolormesh(xe, ye, np.zeros((NG, NG)), cmap="RdBu_r", vmin=-VMAX, vmax=VMAX,
                       shading="flat", rasterized=True)
    ims.append(im)
    ax.set_xlim(-3.2, LX)
    ax.set_ylim(0, LY)
    ax.set_aspect("equal")
    ax.axvspan(-3.2, 0, color="0.85", zorder=0)
    ax.set_xlabel(TXT["xl"], labelpad=1)
    if i == 0:
        ax.set_ylabel(TXT["yl"])
    ax.set_title(TXT["panel"].format("ab"[i], b, b / L), loc="left", fontsize=17)
    for yb in np.arange(0, LY + 1e-9, b):
        ax.plot([-3.2, 0], [yb, yb], color="0.55", lw=0.6)
    ln, = ax.plot([], [], color="k", lw=1.6)
    pads.append(ln)
    # direction arrows (target, and spurious in panel b)
    ox, oy = 36.0, 25.0
    for ang, lab, ls in ([(THETA, TXT["target"], "-")] +
                         ([(-48.0, TXT["spur"], "--")] if i == 1 else [])):
        dx, dy = 7 * np.cos(np.radians(ang)), 7 * np.sin(np.radians(ang))
        ax.annotate("", xy=(ox + dx, oy + dy), xytext=(ox, oy),
                    arrowprops=dict(arrowstyle="-|>", lw=2.0, color="k", ls=ls, mutation_scale=18))
        ax.text(ox + dx * 1.1, oy + dy * 1.1 + (1.5 if ang > 0 else -1.5), lab, fontsize=14,
                ha="center", va="bottom" if ang > 0 else "top",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    ax.text(0.98, 0.02, TXT["note_a"] if i == 0 else TXT["note_b"], transform=ax.transAxes,
            ha="right", va="bottom", fontsize=14,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.6", alpha=0.9))
cb = fig.colorbar(ims[0], cax=cax)
cb.set_label(TXT["eta"])


def draw(t):
    for im, ln, cs in zip(ims, pads, cases):
        im.set_array(cs.eta(t).ravel())
        xi = cs.paddle(t) if t > 0 else np.zeros(cs.r)
        bw = LY / cs.r                       # each paddle: a vertical segment at x = xi_j
        yy = np.column_stack([cs.yj - bw / 2, cs.yj + bw / 2]).ravel()
        xx = np.repeat(xi, 2) * XI_SCALE - 1.6
        ln.set_data(xx, yy)
    ttxt.set_text(TXT["time"].format(t))


def check():
    for cs, b in zip(cases, WIDTHS):
        e = cs.eta(24.0)
        q = KY - 2 * np.pi / b
        spur = np.degrees(np.arcsin(q / K)) if abs(q) < K else None
        print(f"b={b:g} m r={cs.r} b/L={b / L:.3f} limit={1 / (1 + np.sin(np.radians(THETA))):.3f}"
              f" spurious angle={spur}  max|eta|(t=24 s)={np.abs(e).max():.3f} m")
    print(f"K={K:.4f} 1/m  L={L:.3f} m  Ky={KY:.4f} 1/m")


if __name__ == "__main__":
    sfx = TXT["suffix"]
    check()
    draw(24.0)
    fig.savefig(OUT / f"snake_wavemaker_basin_frame{sfx}.png", dpi=150)
    if not ARGS.still:
        writer = FFMpegWriter(fps=FPS, codec="libx264",
                              extra_args=["-pix_fmt", "yuv420p", "-crf", "18", "-preset", "veryfast"])
        n = int(DURATION * FPS)
        with writer.saving(fig, str(OUT / f"snake_wavemaker_basin{sfx}.mp4"), dpi=150):
            for i in range(n):
                draw(T_END * i / (n - 1))
                writer.grab_frame()
    plt.close(fig)
