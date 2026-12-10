"""Delta function as the limit of a sequence of functions (animation).

Produces delta_function_sequences.mp4 (1920x1080, 30 fps, 20 s) and
delta_function_sequences_frame.png in the folder of this script.
With --lang zh the labels are in Traditional Chinese and the files end in _zh
(needs a Traditional Chinese font: Noto Sans CJK TC or Microsoft JhengHei).
With --still only the still frame is written.
Needs numpy, matplotlib and ffmpeg on the PATH.

Two delta sequences with width parameter eps (eps -> 0):
  rectangular  d_eps(x) = 1/eps            for |x| < eps/2, 0 otherwise
  Gaussian     d_eps(x) = exp(-(x/eps)^2) / (eps sqrt(pi))
Every member has unit area. Panels:
  (a), (b)  the two sequences; peak 1/eps (rectangle) or 1/(eps sqrt(pi)) grows
            without bound while the area stays 1;
  (c)       sifting property: int g(x) d_eps(x - x0) dx -> g(x0); for the
            Gaussian and g(x) = 1.2 + 0.5 sin 2x the integral is exactly
            1.2 + 0.5 sin(2 x0) exp(-eps^2);
  (d)       running integral H_eps(x) = int_{-inf}^x d_eps -> unit step, i.e. a
            jump of 1 at the delta location: the jump condition
            sigma(x3+) - sigma(x3-) = f_hat of Eq. (2-64) in Book 4, Ch. 2.
eps is held at 1 for 2 s, decreases geometrically from 1 to 0.02 over 14 s,
and is held at 0.02 for the last 4 s.
"""
import argparse
from math import erf
from pathlib import Path
import numpy as np
import logging
import matplotlib
matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter

OUT = Path(__file__).resolve().parent
FPS, DURATION = 30, 20.0
EPS0, EPS1 = 1.0, 0.02
T_HOLD0, T_SHRINK = 2.0, 14.0
X0 = 0.5                     # delta location in panel (c)
YMAX = 5.5                   # display limit for the sequences

ap = argparse.ArgumentParser()
ap.add_argument("--lang", choices=["en", "zh"], default="en")
ap.add_argument("--still", action="store_true")
ARGS = ap.parse_args()
LANG = ARGS.lang
TXT = {
    "en": dict(title="The Dirac delta function as the limit of unit-area functions",
               a="(a) Rectangular pulse", b="(b) Gaussian",
               c="(c) Sifting property (Gaussian)", d="(d) Running integral → unit step",
               area="area = {:.4f}", peak="peak = {:.4g} ↑",
               g="$g(x)$", prod=r"$g(x)\,\delta_\varepsilon(x-x_0)$",
               sift=r"$\int g\,\delta_\varepsilon\,dx$ = {:.4f}" + "\n" + r"$g(x_0)$ = {:.4f}",
               rect="rectangular", gauss="Gaussian",
               jump="jump = 1 at x = 0\n" + r"(cf. $[\sigma]=\hat{f}$, Eq. 2-64)",
               suffix=""),
    "zh": dict(title="Delta 函數：面積為 1、寬度趨近零的函數數列",
               a="(a) 矩形脈衝", b="(b) 高斯函數",
               c="(c) 篩選性質（高斯函數）", d="(d) 積分 → 單位階梯函數",
               area="面積 = {:.4f}", peak="峰值 = {:.4g} ↑",
               g="$g(x)$", prod=r"$g(x)\,\delta_\varepsilon(x-x_0)$",
               sift=r"$\int g\,\delta_\varepsilon\,dx$ = {:.4f}" + "\n" + r"$g(x_0)$ = {:.4f}",
               rect="矩形", gauss="高斯",
               jump="在 x = 0 躍升 1\n" + r"對應式 (2-64) $[\sigma]=\hat{f}$",
               suffix="_zh"),
}[LANG]

plt.rcParams.update({"font.size": 17, "savefig.bbox": "standard",
                     "axes.spines.top": False, "axes.spines.right": False})
if LANG == "zh":
    plt.rcParams["font.family"] = ["Noto Sans CJK TC", "Microsoft JhengHei", "DejaVu Sans"]
C_RECT, C_GAUSS, C_G, C_FILL = "#1f618d", "#c0392b", "#34495e", "#f5b7b1"

x = np.linspace(-2.0, 2.0, 8001)                 # display grid (dx = 5e-4)
xw = np.linspace(-12.0, 12.0, 240001)            # wide grid for integrals (dx = 1e-4)
verf = np.vectorize(erf)


def g(xx):
    return 1.2 + 0.5 * np.sin(2.0 * xx)


def rect(xx, e):
    return np.where(np.abs(xx) < e / 2, 1.0 / e, 0.0)


def gauss(xx, e):
    return np.exp(-(xx / e) ** 2) / (e * np.sqrt(np.pi))


def rect_outline(e):
    """Exact outline of the rectangle (avoids grid sampling of the edges)."""
    return (np.array([-2, -e / 2, -e / 2, e / 2, e / 2, 2]),
            np.array([0, 0, 1 / e, 1 / e, 0, 0]))


def eps_at(t):
    if t <= T_HOLD0:
        return EPS0
    s = min((t - T_HOLD0) / T_SHRINK, 1.0)
    return EPS0 * (EPS1 / EPS0) ** s


fig, axs = plt.subplots(2, 2, figsize=(12.8, 7.2), dpi=150)
fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.10, hspace=0.42, wspace=0.16)
fig.text(0.06, 0.965, TXT["title"], fontsize=24, va="top")
etxt = fig.text(0.98, 0.965, "", fontsize=24, va="top", ha="right")
(axa, axb), (axc, axd) = axs
for ax, ttl in zip((axa, axb, axc, axd), (TXT["a"], TXT["b"], TXT["c"], TXT["d"])):
    ax.set_xlim(-2, 2)
    ax.set_title(ttl, loc="left", fontsize=19)
    ax.set_xlabel("x", labelpad=0)
for ax in (axa, axb, axc):
    ax.set_ylim(0, YMAX)
axd.set_ylim(-0.1, 1.25)
axd.set_yticks([0, 0.5, 1])

S = {}
S["a_line"], = axa.plot([], [], color=C_RECT, lw=2.2)
S["b_line"], = axb.plot([], [], color=C_GAUSS, lw=2.2)
for key, ax in (("a", axa), ("b", axb)):
    S[key + "_area"] = ax.text(0.98, 0.90, "", transform=ax.transAxes, ha="right", va="top",
                               fontsize=18)
    S[key + "_peak"] = ax.text(0.02, 0.90, "", transform=ax.transAxes, ha="left", va="top",
                               fontsize=18)
    S[key + "_fill"] = None
axc.plot(x, g(x), color=C_G, lw=1.8, label=TXT["g"])
axc.axvline(X0, color="0.6", lw=1, ls="--")
axc.set_xticks([-2, -1, 0, X0, 1, 2], ["−2", "−1", "0", "$x_0$", "1", "2"])
S["c_line"], = axc.plot([], [], color=C_GAUSS, lw=2.0, label=TXT["prod"])
S["c_fill"] = None
S["c_txt"] = axc.text(0.02, 0.96, "", transform=axc.transAxes, ha="left", va="top", fontsize=17)
axc.legend(loc="upper left", bbox_to_anchor=(0.0, 0.66), fontsize=15, frameon=False)
axd.plot([-2, 0, 0, 2], [0, 0, 1, 1], color="0.75", lw=6, solid_capstyle="butt", zorder=1)
S["d_rect"], = axd.plot([], [], color=C_RECT, lw=2.2, label=TXT["rect"], zorder=3)
S["d_gauss"], = axd.plot([], [], color=C_GAUSS, lw=2.2, label=TXT["gauss"], zorder=3)
axd.legend(loc="center right", fontsize=15, frameon=False)
axd.text(0.03, 0.92, TXT["jump"], transform=axd.transAxes, ha="left", va="top", fontsize=16)


def refill(key, ax, xx, yy, color):
    if S[key] is not None:
        S[key].remove()
    S[key] = ax.fill_between(xx, 0, np.minimum(yy, YMAX), color=color, alpha=0.35, lw=0)


def draw(e):
    # (a) rectangle
    xr, yr = rect_outline(e)
    S["a_line"].set_data(xr, np.minimum(yr, YMAX))
    refill("a_fill", axa, xr, yr, C_RECT)
    S["a_area"].set_text(TXT["area"].format(np.trapezoid(yr, xr)))   # exact outline
    pk = 1 / e
    S["a_peak"].set_text(TXT["peak"].format(pk) if pk > YMAX else "")
    # (b) Gaussian
    yg = gauss(x, e)
    S["b_line"].set_data(x, np.minimum(yg, YMAX))
    refill("b_fill", axb, x, yg, C_GAUSS)
    S["b_area"].set_text(TXT["area"].format(np.trapezoid(gauss(xw, e), xw)))
    pk = 1 / (e * np.sqrt(np.pi))
    S["b_peak"].set_text(TXT["peak"].format(pk) if pk > YMAX else "")
    # (c) sifting
    yp = g(x) * gauss(x - X0, e)
    S["c_line"].set_data(x, np.minimum(yp, YMAX))
    refill("c_fill", axc, x, yp, C_FILL)
    integ = np.trapezoid(g(xw) * gauss(xw - X0, e), xw)
    S["c_txt"].set_text(TXT["sift"].format(integ, g(X0)))
    # (d) running integrals
    S["d_rect"].set_data(x, np.clip((x + e / 2) / e, 0, 1))
    S["d_gauss"].set_data(x, 0.5 * (1 + verf(x / e)))
    etxt.set_text(rf"$\varepsilon$ = {e:.3f}")


def check():
    """Numerical checks printed before rendering."""
    for e in (1.0, 0.1, 0.02):
        ar = np.trapezoid(*rect_outline(e)[::-1])
        ag = np.trapezoid(gauss(xw, e), xw)
        si = np.trapezoid(g(xw) * gauss(xw - X0, e), xw)
        ex = 1.2 + 0.5 * np.sin(2 * X0) * np.exp(-e ** 2)
        print(f"eps={e:<5g} area rect={ar:.5f} gauss={ag:.6f}  sift={si:.6f} exact={ex:.6f}"
              f"  g(x0)={g(X0):.6f}")


if __name__ == "__main__":
    sfx = TXT["suffix"]
    check()
    draw(0.15)
    fig.savefig(OUT / f"delta_function_sequences_frame{sfx}.png", dpi=150)
    if not ARGS.still:
        writer = FFMpegWriter(fps=FPS, codec="libx264",
                              extra_args=["-pix_fmt", "yuv420p", "-crf", "18",
                                          "-preset", "veryfast"])
        with writer.saving(fig, str(OUT / f"delta_function_sequences{sfx}.mp4"), dpi=150):
            for i in range(int(DURATION * FPS)):
                draw(eps_at(i / FPS))
                writer.grab_frame()
    plt.close(fig)
