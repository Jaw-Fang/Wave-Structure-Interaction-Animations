"""Irregular sea as a superposition of regular waves (animation).

Produces irregular_sea_superposition.mp4 (1920x1080, 30 fps, 20 s) and
irregular_sea_superposition_frame.png in the folder of this script.
With --lang zh the labels are in Traditional Chinese and the files end in _zh
(needs Noto Sans CJK TC or Microsoft JhengHei). With --still only the frame is saved.
Needs numpy, matplotlib and ffmpeg on the PATH.

Left (as Fig. 3-1 of Lee, Fundamental Wave Theory for Ocean Structures):
  regular waves a_n cos(k_n x - w_n t + phi_n) with a = 1.0, 0.8, 0.6, k = 1, 2, 3,
  phi = 0, 1.0, 2.2 (dimensionless x), deep-water dispersion w_n = W0 sqrt(k_n),
  W0 = 2 pi / 4 s, so each component travels at its own speed; red line = their sum.
Right: short-crested random sea, linear superposition of N_F x N_D components,
  JONSWAP frequency spectrum (gamma = 3.3) scaled to Hs, Tp, directional spreading
  D(theta) ~ cos^(2s)(theta/2), s = 10, deep water k = w^2/g, random phases (seed 1).
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import LightSource

OUT = Path(__file__).resolve().parent
FPS, SECONDS = 30, 20
G = 9.81
HS, TP, GAMMA, S_SPREAD = 1.5, 6.0, 3.3, 10
N_F, N_D = 60, 36
SIDE, NG = 200.0, 121          # domain side (m) and grid points per side
Z_LIM, BOX_Z = 2.5, 0.15       # vertical limits (m) and box height ratio
VEX = BOX_Z * SIDE / (2 * Z_LIM)

ap = argparse.ArgumentParser()
ap.add_argument("--lang", choices=["en", "zh"], default="en")
ap.add_argument("--still", action="store_true")
args = ap.parse_args()
TXT = {
    "en": dict(title="Irregular waves: a superposition of regular waves",
               left="Three regular waves and their sum (Fig. 3-1);\neach travels at its own deep-water speed",
               rows=["irregular wave", "regular wave 1", "regular wave 2", "regular wave 3"],
               right=f"Short-crested random sea: {N_F * N_D:,} regular waves\n"
                     f"JONSWAP spectrum, $H_s$ = {HS:g} m, $T_p$ = {TP:g} s; vertical scale ×{VEX:.0f}",
               x="x (m)", y="y (m)", t="t = {:4.1f} s", suffix=""),
    "zh": dict(title="不規則波浪：規則波的疊加",
               left="三個規則波與其疊加（圖 3-1）；\n各成分波以各自的深水波速前進",
               rows=["不規則波", "規則波 1", "規則波 2", "規則波 3"],
               right=f"短峰不規則海面：{N_F * N_D:,} 個規則波疊加\n"
                     f"JONSWAP 波譜，$H_s$ = {HS:g} m，$T_p$ = {TP:g} s；垂直放大 {VEX:.0f} 倍",
               x="x (m)", y="y (m)", t="t = {:4.1f} s", suffix="_zh"),
}[args.lang]

plt.rcParams.update({"font.size": 18, "savefig.bbox": "standard", "mathtext.fontset": "dejavusans"})
if args.lang == "zh":
    _have = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = [f for f in ("Noto Sans CJK TC", "Microsoft JhengHei") if f in _have] + ["DejaVu Sans"]
RED, BLUE = "#b22222", "#1f4e9c"

# ---------- left: three components of Fig. 3-1 ----------
xs = np.linspace(-12, 12, 1200)
A_C, K_C, P_C = np.array([1.0, 0.8, 0.6]), np.array([1.0, 2.0, 3.0]), np.array([0.0, 1.0, 2.2])
W_C = (2 * np.pi / 4.0) * np.sqrt(K_C)


def comps(t):
    return A_C[:, None] * np.cos(K_C[:, None] * xs[None, :] - W_C[:, None] * t + P_C[:, None])


# ---------- right: directional random sea ----------
rng = np.random.default_rng(1)
fp = 1 / TP
f = np.linspace(0.6 * fp, 2.5 * fp, N_F)
df = f[1] - f[0]
sig = np.where(f <= fp, 0.07, 0.09)
S = f ** -5 * np.exp(-1.25 * (fp / f) ** 4) * GAMMA ** np.exp(-((f - fp) ** 2) / (2 * sig ** 2 * fp ** 2))
S *= (HS ** 2 / 16) / np.sum(S * df)                     # scale to m0 = Hs^2 / 16
th = np.linspace(-np.pi, np.pi, N_D, endpoint=False)
dth = th[1] - th[0]
D = np.cos(th / 2) ** (2 * S_SPREAD)
D /= np.sum(D * dth)
FF, TT = np.meshgrid(f, th, indexing="ij")
amp = np.sqrt(2 * S[:, None] * D[None, :] * df * dth).ravel()
w = 2 * np.pi * FF.ravel()
k = w ** 2 / G
kx, ky = k * np.cos(TT.ravel()), k * np.sin(TT.ravel())
phase = rng.uniform(0, 2 * np.pi, amp.size)
gx = np.linspace(0, SIDE, NG)
EX = np.exp(1j * np.outer(kx, gx))                      # (N, NG)
EY = np.exp(1j * np.outer(ky, gx))                      # (N, NG)
XX, YY = np.meshgrid(gx, gx, indexing="ij")


def sea(t):
    c = amp * np.exp(1j * (phase - w * t))
    return np.real((EX * c[:, None]).T @ EY)           # eta[ix, iy]


ls = LightSource(azdeg=315, altdeg=35)
cmap = plt.get_cmap("Blues_r")

fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
fig.text(0.02, 0.965, TXT["title"], fontsize=24, va="top")
fig.text(0.02, 0.885, TXT["left"], fontsize=16, va="top", color="#444444")
fig.text(0.50, 0.885, TXT["right"], fontsize=16, va="top", color="#444444")
lax = [fig.add_axes([0.165, 0.11 + i * 0.16, 0.30, 0.145]) for i in range(4)][::-1]
lines = []
for i, ax in enumerate(lax):
    ax.set_xlim(-12, 12)
    ax.set_ylim(-2.6, 2.6)
    ax.axhline(0, color="0.7", lw=0.8)
    ax.set_yticks([])
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    if i < 3:
        ax.spines["bottom"].set_visible(False)
        ax.set_xticks([])
    else:
        ax.set_xticks([-10, -5, 0, 5, 10])
        ax.set_xlabel("$x$", labelpad=0)
    ax.text(-0.03, 0.5, TXT["rows"][i], transform=ax.transAxes, ha="right", va="center",
            fontsize=16, color=RED if i == 0 else BLUE)
    lines.append(ax.plot([], [], color=RED if i == 0 else BLUE, lw=2.2 if i == 0 else 1.6)[0])
ax3 = fig.add_axes([0.47, 0.0, 0.53, 0.84], projection="3d")
ttxt = fig.text(0.985, 0.03, "", fontsize=18, ha="right")
surf = None


def draw(t):
    global surf
    c = comps(t)
    lines[0].set_data(xs, c.sum(0))
    for i in range(3):
        lines[i + 1].set_data(xs, c[i])
    eta = sea(t)
    rgb = ls.shade(eta, cmap=cmap, vert_exag=6, blend_mode="soft", vmin=-Z_LIM, vmax=Z_LIM)
    if surf is not None:
        surf.remove()
    surf = ax3.plot_surface(XX, YY, eta, facecolors=rgb, rstride=1, cstride=1,
                            linewidth=0, antialiased=False, shade=False)
    ttxt.set_text(TXT["t"].format(t))


ax3.set_xlim(0, SIDE)
ax3.set_ylim(0, SIDE)
ax3.set_zlim(-Z_LIM, Z_LIM)
ax3.set_box_aspect((1, 1, BOX_Z))
ax3.view_init(elev=28, azim=-60)
ax3.set_xlabel(TXT["x"], labelpad=22)
ax3.set_ylabel(TXT["y"], labelpad=22)
ax3.set_zticks([])
ax3.set_xticks([0, 100, 200])
ax3.set_yticks([100, 200])
for a in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
    a.pane.set_alpha(0.0)

if __name__ == "__main__":
    sfx = TXT["suffix"]
    draw(3.0)
    fig.savefig(OUT / f"irregular_sea_superposition_frame{sfx}.png", dpi=150)
    if not args.still:
        writer = FFMpegWriter(fps=FPS, codec="libx264",
                              extra_args=["-pix_fmt", "yuv420p", "-crf", "18", "-preset", "veryfast"])
        with writer.saving(fig, str(OUT / f"irregular_sea_superposition{sfx}.mp4"), dpi=150):
            for i in range(FPS * SECONDS):
                draw(i / FPS)
                writer.grab_frame()
    plt.close(fig)
