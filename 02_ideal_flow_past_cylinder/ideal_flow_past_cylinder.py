"""Ideal (potential) flow past a fixed circular cylinder (animation).

Produces ideal_flow_past_cylinder.mp4 (1920x1080, 30 fps, 20 s) and
ideal_flow_past_cylinder_frame.png in the folder of this script.
With --lang zh the labels are in Traditional Chinese and the files end in _zh
(needs Noto Sans CJK TC or Microsoft JhengHei). With --still only the frame is saved.
Needs numpy, matplotlib and ffmpeg on the PATH.

Potential flow of a uniform stream U past a circle of radius a (Lee, Fundamental
Wave Theory for Ocean Structures, Eq. 2-57, theta measured from the upstream axis):
  Phi = U r (1 + a^2/r^2) cos(theta),  u = -grad(Phi)
In Cartesian form with the stream along +x (lengths in units of a, time in a/U):
  u = U [1 - a^2 (x^2 - y^2) / r^4],  v = -U a^2 (2 x y) / r^4
  stream function psi = U y (1 - a^2 / r^2)
  surface pressure coefficient Cp = (p - p_inf) / (rho U^2 / 2) = 1 - 4 sin^2(theta)
Fluid particles are released in vertical lines and moved with the exact velocity
field by fourth-order Runge-Kutta steps.
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.collections import LineCollection

OUT = Path(__file__).resolve().parent
FPS, SECONDS = 30, 20
DT_FRAME = 0.05          # time step per frame, in units of a/U
RELEASE = 0.8            # time between released lines of particles
SUB = 4                  # Runge-Kutta sub-steps per frame

ap = argparse.ArgumentParser()
ap.add_argument("--lang", choices=["en", "zh"], default="en")
ap.add_argument("--still", action="store_true")
args = ap.parse_args()
TXT = {
    "en": dict(title="Ideal (potential) flow past a circular cylinder",
               sub="grey: streamlines;  dots: fluid particles released in vertical lines",
               cp="surface\npressure $C_p$", stag="stagnation point",
               flow="flow  $U$", suffix=""),
    "zh": dict(title="理想流（勢流）通過圓形斷面",
               sub="灰線：流線；圓點：成行釋放的流體粒子",
               cp="表面壓力\n係數 $C_p$", stag="停滯點",
               flow="流速  $U$", suffix="_zh"),
}[args.lang]

plt.rcParams.update({"font.size": 20, "savefig.bbox": "standard", "mathtext.fontset": "dejavusans"})
if args.lang == "zh":
    _have = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = [f for f in ("Noto Sans CJK TC", "Microsoft JhengHei") if f in _have] + ["DejaVu Sans"]
DOT, STREAM, BODY = "#1f4e79", "#b0b7bf", "#ffffff"

XL, XR, YB, YT = -4.3, 4.3, -2.05, 2.05


def vel(x, y):
    r2 = x * x + y * y
    r4 = r2 * r2
    return 1.0 - (x * x - y * y) / r4, -2.0 * x * y / r4


def rk4(x, y, h):
    k1 = vel(x, y)
    k2 = vel(x + h / 2 * k1[0], y + h / 2 * k1[1])
    k3 = vel(x + h / 2 * k2[0], y + h / 2 * k2[1])
    k4 = vel(x + h * k3[0], y + h * k3[1])
    return (x + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
            y + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]))


# particles: each release is a vertical line at x = X0 (no particle on y = 0,
# where the stagnation point would hold it forever)
X0 = XL - 0.3
Y_LINE = np.arange(YB + 0.06, YT, 0.12)
px = np.empty(0)
py = np.empty(0)
t = -14.0                # run ahead so that the frame is full at the start
t_next = t


def advance():
    global px, py, t, t_next
    if t >= t_next - 1e-9:
        px = np.r_[px, np.full(Y_LINE.size, X0)]
        py = np.r_[py, Y_LINE]
        t_next += RELEASE
    for _ in range(SUB):
        px, py = rk4(px, py, DT_FRAME / SUB)
    keep = px < XR + 0.3
    px, py = px[keep], py[keep]
    t += DT_FRAME


while t < 0:
    advance()

fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
ax = fig.add_axes([0.02, 0.02, 0.86, 0.80])
ax.set_xlim(XL, XR)
ax.set_ylim(YB, YT)
ax.set_aspect("equal", anchor="W")
ax.axis("off")
fig.text(0.02, 0.965, TXT["title"], fontsize=24, va="top")
fig.text(0.02, 0.895, TXT["sub"], fontsize=18, va="top", color="#444444")

# streamlines psi = y (1 - 1/r^2)
gx, gy = np.meshgrid(np.linspace(XL, XR, 700), np.linspace(YB, YT, 340))
r2 = gx ** 2 + gy ** 2
psi = np.where(r2 > 1, gy * (1 - 1 / np.maximum(r2, 1e-9)), np.nan)
ax.contour(gx, gy, psi, levels=np.arange(-2.0, 2.01, 0.2), colors=STREAM, linewidths=0.9, linestyles="solid", zorder=1)

# cylinder with surface Cp as a coloured ring (theta from the upstream axis)
th = np.linspace(0, 2 * np.pi, 361)
xs, ys = -np.cos(th), np.sin(th)
cp = 1 - 4 * np.sin(th) ** 2
ax.fill(xs, ys, color=BODY, zorder=3)
seg = np.stack([np.c_[xs[:-1], ys[:-1]], np.c_[xs[1:], ys[1:]]], axis=1)
norm = matplotlib.colors.TwoSlopeNorm(vmin=-3, vcenter=0, vmax=1)
ring = LineCollection(seg, cmap="RdBu_r", norm=norm, linewidths=9, zorder=4)
ring.set_array(0.5 * (cp[:-1] + cp[1:]))
ax.add_collection(ring)
cax = fig.add_axes([0.905, 0.22, 0.018, 0.45])
cb = fig.colorbar(ring, cax=cax, ticks=[-3, -2, -1, 0, 1])
cb.ax.tick_params(labelsize=18)
cb.outline.set_visible(False)
fig.text(0.985, 0.70, TXT["cp"], fontsize=18, va="bottom", ha="right")

for xx, ha in ((-1.0, "right"), (1.0, "left")):
    ax.annotate(TXT["stag"], xy=(xx, 0), xytext=(xx * 1.55, -0.62), fontsize=18, ha=ha,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
                arrowprops=dict(arrowstyle="-", color="#555555", lw=1.0), zorder=6)
ax.annotate(TXT["flow"], xy=(XL + 1.35, YT - 0.25), xytext=(XL + 0.05, YT - 0.25), fontsize=18,
            va="center", arrowprops=dict(arrowstyle="-|>", color="k", lw=1.6), zorder=6)

dots = ax.scatter(px, py, s=14, color=DOT, zorder=2, lw=0)


def draw():
    dots.set_offsets(np.c_[px, py])


if __name__ == "__main__":
    sfx = TXT["suffix"]
    for _ in range(30):
        advance()
    draw()
    fig.savefig(OUT / f"ideal_flow_past_cylinder_frame{sfx}.png", dpi=150)
    if not args.still:
        writer = FFMpegWriter(fps=FPS, codec="libx264",
                              extra_args=["-pix_fmt", "yuv420p", "-crf", "18", "-preset", "veryfast"])
        with writer.saving(fig, str(OUT / f"ideal_flow_past_cylinder{sfx}.mp4"), dpi=150):
            for _ in range(FPS * SECONDS):
                advance()
                draw()
                writer.grab_frame()
    plt.close(fig)
