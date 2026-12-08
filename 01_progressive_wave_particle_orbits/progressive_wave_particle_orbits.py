"""Water-particle orbits under a linear progressive wave (animation).

Produces progressive_wave_particle_orbits.mp4 (1920x1080, 30 fps, 20 s) and
progressive_wave_particle_orbits_frame.png in the folder of this script.
With --lang zh the labels are in Traditional Chinese and the files end in _zh
(needs a Traditional Chinese font: Noto Sans CJK TC or Microsoft JhengHei).
Needs numpy, matplotlib and ffmpeg on the PATH.

Linear (Airy) wave theory, lengths in units of the wavelength L:
  eta  = (H/2) cos(kx - wt)
  xi   = -(H/2) cosh k(z+h) / sinh kh * sin(kx - wt)
  zeta =  (H/2) sinh k(z+h) / sinh kh * cos(kx - wt)
Both cases are drawn at true scale. Red crosses keep their orientation because
the flow is irrotational.
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter

OUT = Path(__file__).resolve().parent
FPS, FRAMES_PER_PERIOD, N_PERIODS = 30, 60, 10

ap = argparse.ArgumentParser()
ap.add_argument("--lang", choices=["en", "zh"], default="en")
LANG = ap.parse_args().lang
TXT = {
    "en": dict(title="Water-particle orbits under a progressive wave (linear theory)",
               deep="Deep water", shallow="Shallow water",
               scale="true scale ({n:g} wavelength{s} shown)", direction="wave direction  →",
               sep=", ", suffix=""),
    "zh": dict(title="進行波作用下水粒子的運動軌跡（線性理論）",
               deep="深水", shallow="淺水",
               scale="真實比例（顯示 {n:g} 個波長）", direction="波浪前進方向  →",
               sep="，", suffix="_zh"),
}[LANG]

plt.rcParams.update({"font.size": 20, "savefig.bbox": "standard"})
if LANG == "zh":
    plt.rcParams["font.family"] = ["Noto Sans CJK TC", "Microsoft JhengHei", "DejaVu Sans"]
FOCAL, WATER, SURF, DOT, ORB = "#c0392b", "#d6eaf8", "#1f618d", "#34495e", "#95a5a6"

L = 1.0
k = 2 * np.pi / L
cases = [
    dict(name=TXT["deep"], kh=np.pi, H_L=0.08, span=2.0, dx=1 / 8,
         zlev=np.array([0, -0.06, -0.13, -0.22, -0.35])),
    dict(name=TXT["shallow"], kh=np.pi / 5, H_L=0.04, span=1.0, dx=1 / 12, zlev=None),
]
for c in cases:
    c["h"] = c["kh"] / k
    c["a"] = c["H_L"] * L / 2
    if c["zlev"] is None:
        c["zlev"] = np.array([0, -0.25, -0.5, -0.75, -1.0]) * c["h"]
    c["x0"] = np.arange(c["dx"] / 2, c["span"], c["dx"])
    c["xf"] = np.linspace(0, c["span"], 500)
    c["XF"] = c["x0"][len(c["x0"]) // 2]
    c["top"] = c["a"] + 0.012
    c["d"] = min(0.022 * c["span"], 0.35 * np.min(np.abs(np.diff(c["zlev"]))))


def disp(c, x0, z0, ph):
    s = np.sinh(c["kh"])
    th = k * x0 - ph
    xi = -c["a"] * np.cosh(k * (z0 + c["h"])) / s * np.sin(th)
    ze = c["a"] * np.sinh(k * (z0 + c["h"])) / s * np.cos(th)
    return xi, ze


fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
W, X0F = 0.94, 0.03


def ax_rect(c, ytop):
    hin = (c["top"] + c["h"] + 0.012) / (c["span"] + 0.02) * W * 12.8
    return [X0F, ytop - hin / 7.2, W, hin / 7.2]


r0 = ax_rect(cases[0], 0.84)
r1 = ax_rect(cases[1], r0[1] - 0.10)
axes = [fig.add_axes(r0), fig.add_axes(r1)]
fig.text(X0F, 0.965, TXT["title"], fontsize=24, va="top")
for ax, c in zip(axes, cases):
    h = c["h"]
    ax.set_xlim(-0.01, c["span"] + 0.01)
    ax.set_ylim(-h - 0.012, c["top"])
    ax.set_aspect("equal", adjustable="box", anchor="W")
    ax.axis("off")
    ax.fill_between([-0.01, c["span"] + 0.01], -h - 0.012, -h, color="#d5c4a1", zorder=0, lw=0)
    ax.plot([-0.01, c["span"] + 0.01], [-h] * 2, color="#7d6608", lw=1.5, zorder=1)
    scale = TXT["scale"].format(n=c["span"], s="s" if c["span"] > 1 else "")
    ax.text(0, 1.04, f"{c['name']}{TXT['sep']}kh = {c['kh']:.2f}{TXT['sep']}{scale}",
            transform=ax.transAxes, fontsize=20, va="bottom")
    tt = np.linspace(0, 2 * np.pi, 80)
    for z0 in c["zlev"]:
        for xx in c["x0"]:
            xi, ze = disp(c, xx, z0, tt)
            ax.plot(xx + xi, z0 + ze, color=ORB, lw=0.6, zorder=2)
    c["fill"] = None
    c["line"], = ax.plot([], [], color=SURF, lw=2.2, zorder=4)
    c["dots"] = ax.scatter([], [], s=22, color=DOT, zorder=5)
    c["cross"] = [ax.plot([], [], color=FOCAL, lw=2.2, zorder=6)[0] for _ in range(2 * len(c["zlev"]))]
    c["ax"] = ax
axes[0].text(1.0, 1.04, TXT["direction"], transform=axes[0].transAxes,
             fontsize=20, ha="right", va="bottom")
ttxt = axes[1].text(1.0, 1.04, "", transform=axes[1].transAxes, fontsize=20, ha="right", va="bottom")


def draw(ph):
    for c in cases:
        ax, xf = c["ax"], c["xf"]
        eta = c["a"] * np.cos(k * xf - ph)
        if c["fill"] is not None:
            c["fill"].remove()
        c["fill"] = ax.fill_between(xf, -c["h"], eta, color=WATER, zorder=1.5, lw=0)
        c["line"].set_data(xf, eta)
        X, Z = np.meshgrid(c["x0"], c["zlev"])
        xi, ze = disp(c, X, Z, ph)
        c["dots"].set_offsets(np.c_[(X + xi).ravel(), (Z + ze).ravel()])
        d = c["d"]
        for i, z0 in enumerate(c["zlev"]):
            xi, ze = disp(c, c["XF"], z0, ph)
            xc, zc = c["XF"] + xi, z0 + ze
            c["cross"][2 * i].set_data([xc - d, xc + d], [zc, zc])
            c["cross"][2 * i + 1].set_data([xc, xc], [zc - d, zc + d])
    ttxt.set_text(f"t / T = {ph / (2 * np.pi):.2f}")


if __name__ == "__main__":
    sfx = TXT["suffix"]
    draw(0.6)
    fig.savefig(OUT / f"progressive_wave_particle_orbits_frame{sfx}.png", dpi=150)
    writer = FFMpegWriter(fps=FPS, codec="libx264",
                          extra_args=["-pix_fmt", "yuv420p", "-crf", "18", "-preset", "veryfast"])
    phases = np.linspace(0, 2 * np.pi, FRAMES_PER_PERIOD, endpoint=False)
    with writer.saving(fig, str(OUT / f"progressive_wave_particle_orbits{sfx}.mp4"), dpi=150):
        for _ in range(N_PERIODS):
            for ph in phases:
                draw(ph)
                writer.grab_frame()
    plt.close(fig)
