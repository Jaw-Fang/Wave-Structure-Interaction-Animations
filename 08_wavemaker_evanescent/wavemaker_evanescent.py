"""Piston and flap wavemakers: progressive and evanescent waves (animation).

Produces wavemaker_evanescent.mp4 (1920x1080, 30 fps, 20 s) and
wavemaker_evanescent_frame.png in the folder of this script.
With --lang zh the labels are in Traditional Chinese and the files end in _zh
(needs a Traditional Chinese font: Noto Sans CJK TC or Microsoft JhengHei).
With --still only the still frame is written.
Needs numpy, scipy, matplotlib and ffmpeg on the PATH.

Book 1 (Fundamental Wave Theory for Ocean Structures), Chapter 5, steady-state
wavemaker theory, conditions of Problem 1: h = 0.40 m, T = 0.9 s, stroke s0 = 6 cm
(Kh = 2.056, L = 1.223 m), g = 9.8 m/s^2.
  phi = Re{ sum_n A_n cos k_n(z+h) exp(-k_n x) exp(-i w t) },  u = grad phi,
  k_0 = -iK (progressive wave), k_n (n >= 1) from w^2 = -g k_n tan(k_n h) (evanescent),
  paddle displacement xi(z,t) = Re{ X(z) exp(-i w t) }:
    piston X = s0/2,  flap (hinged at the bottom) X = (s0/2)(1 + z/h), Eq. (5-113);
  A_n from the orthogonality of cos k_n(z+h) (Eqs. 5-85 to 5-91), 400 modes.
Checks against the book: piston G = 1.706, A_p = 5.12 cm, evanescent amplitude at the
paddle 1.37 cm and 0.10 cm at x = h; flap G = 1.064 (Eq. 5-114).
Drawn at true scale (0 to 2 m). One wave period (0.9 s) is shown in 2 s and repeated 10 times.
"""
import argparse
import logging
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter

OUT = Path(__file__).resolve().parent
FPS, FRAMES_PER_PERIOD, N_PERIODS = 30, 60, 10
G = 9.8
H, T, S0 = 0.40, 0.9, 0.06
NMODE = 400
XMAX = 2.0

ap = argparse.ArgumentParser()
ap.add_argument("--lang", choices=["en", "zh"], default="en")
ap.add_argument("--still", action="store_true")
ARGS = ap.parse_args()
LANG = ARGS.lang
TXT = {
    "en": dict(title="Piston and flap wavemakers: progressive and evanescent waves (Chapter 5)",
               cond="h = 0.40 m, T = 0.9 s, stroke s₀ = 6 cm, Kh = 2.06, L = 1.22 m; true scale, arrows: water-particle velocity",
               piston="(a) Piston wavemaker", flap="(b) Flap wavemaker (hinged at the bottom)",
               total="free surface", prog="progressive wave only",
               info_p="(a) piston: G = {G:.3f}, H = {H:.1f} cm\nevanescent / progressive:\n{e0:.0f}% at the paddle, {eh:.1f}% at x = h",
               info_f="(b) flap: G = {G:.3f}, H = {H:.1f} cm\nevanescent / progressive:\n{e0:.1f}% at the paddle, {eh:.1f}% at x = h",
               evan="(c) Evanescent part $\\eta-\\eta_p$\n(dashed: envelope)", ecm="$\\eta_e$ (cm)",
               lp="piston", lf="flap",
               xl="x (m)", time="t / T = {:.2f}", suffix=""),
    "zh": dict(title="直推式與直擺式造波板：進行波與振盪波（第 5 章）",
               cond="h = 0.40 m，T = 0.9 s，衝程 s₀ = 6 cm，Kh = 2.06，L = 1.22 m；真實比例，箭頭為水粒子速度",
               piston="(a) 直推式造波板", flap="(b) 直擺式造波板（底部鉸接）",
               total="水面", prog="僅進行波",
               info_p="(a) 直推式：G = {G:.3f}，H = {H:.1f} cm\n振盪波／進行波：\n造波板處 {e0:.0f}%，x = h 處 {eh:.1f}%",
               info_f="(b) 直擺式：G = {G:.3f}，H = {H:.1f} cm\n振盪波／進行波：\n造波板處 {e0:.1f}%，x = h 處 {eh:.1f}%",
               evan="(c) 振盪波 $\\eta-\\eta_p$\n（虛線為包絡線）", ecm="$\\eta_e$ (cm)",
               lp="直推式", lf="直擺式",
               xl="x (m)", time="t / T = {:.2f}", suffix="_zh"),
}[LANG]

plt.rcParams.update({"font.size": 15, "savefig.bbox": "standard"})
if LANG == "zh":
    plt.rcParams["font.family"] = ["Noto Sans CJK TC", "Microsoft JhengHei", "DejaVu Sans"]
WATER, SURF, PROG, PADDLE, BED = "#d6eaf8", "#1f618d", "#c0392b", "#34495e", "#d5c4a1"

W = 2 * np.pi / T
K = brentq(lambda k: G * k * np.tanh(k * H) - W * W, 1e-6, 100)
KN = np.array([brentq(lambda k: W * W + G * k * np.tan(k * H),
                      (m - 0.5) * np.pi / H + 1e-12, m * np.pi / H - 1e-12) for m in range(1, NMODE + 1)])
k = np.r_[-1j * K, KN]                                   # k_0 = -iK
NN = np.r_[H / 2 + np.sinh(2 * K * H) / (4 * K), H / 2 + np.sin(2 * KN * H) / (4 * KN)]
I_PISTON = (S0 / 2) * np.r_[np.sinh(K * H) / K, np.sin(KN * H) / KN]
I_FLAP = (S0 / (2 * H)) * np.r_[H * np.sinh(K * H) / K - (np.cosh(K * H) - 1) / K ** 2,
                                (np.cos(KN * H) - 1) / KN ** 2 + H * np.sin(KN * H) / KN]

x = np.linspace(0, XMAX, 600)
xq = np.arange(0.05, XMAX - 0.02, 0.1)
zq = np.arange(-0.36, -0.01, 0.08)
XQ, ZQ = np.meshgrid(xq, zq)


class Paddle:
    def __init__(s, I, flap):
        s.flap = flap
        s.A = 1j * W * I / (k * NN)                          # phi_x(0,z) = -i w X(z)
        cosh_ = np.cos(k * H)                                # cos k_n h  (cosh K h for n = 0)
        E = np.exp(-np.outer(k, x))
        s.eta_tot = (1j * W / G) * (s.A * cosh_) @ E         # eta = -(1/g) phi_t at z = 0
        s.eta_p = (1j * W / G) * s.A[0] * cosh_[0] * E[0]
        ev = s.eta_tot - s.eta_p
        s.Ap = abs(s.eta_p[0])
        s.e0 = abs(ev[0]) / s.Ap * 100
        s.eh = abs(np.interp(H, x, ev.real) + 1j * np.interp(H, x, ev.imag)) / s.Ap * 100
        Eq = np.exp(-np.multiply.outer(k, XQ))
        s.u = np.sum((-k * s.A)[:, None, None] * np.cos(np.multiply.outer(k, ZQ + H)) * Eq, axis=0)
        s.w = np.sum((-k * s.A)[:, None, None] * np.sin(np.multiply.outer(k, ZQ + H)) * Eq, axis=0)

    def xi(s, z, ph):
        X = (S0 / 2) * ((1 + z / H) if s.flap else np.ones_like(z))
        return X * np.cos(ph)


paddles = [Paddle(I_PISTON, False), Paddle(I_FLAP, True)]

fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
fig.text(0.02, 0.975, TXT["title"], fontsize=21, va="top")
fig.text(0.02, 0.915, TXT["cond"], fontsize=14, va="top", color="0.25")
ttxt = fig.text(0.98, 0.975, "", fontsize=19, va="top", ha="right")
axes = [fig.add_axes([0.02, 0.50, 0.70, 0.31]), fig.add_axes([0.02, 0.08, 0.70, 0.31])]
axe = fig.add_axes([0.785, 0.43, 0.195, 0.33])
art = []
for ax, pdl, ttl in zip(axes, paddles, (TXT["piston"], TXT["flap"])):
    ax.set_xlim(-0.12, XMAX)
    ax.set_ylim(-H - 0.03, 0.09)
    ax.set_aspect("equal", adjustable="box", anchor="W")
    ax.axis("off")
    ax.fill_between([-0.12, XMAX], -H - 0.03, -H, color=BED, lw=0, zorder=0)
    ax.plot([-0.12, XMAX], [-H, -H], color="#7d6608", lw=1.4, zorder=1)
    ax.plot([-0.12, XMAX], [0, 0], color="0.6", lw=0.8, ls="--", zorder=1)
    for m, lab in ((1, "h"), (2, "2h"), (3, "3h")):
        ax.plot([m * H, m * H], [-H, 0.07], color="0.5", lw=0.8, ls=":", zorder=3.5)
        ax.text(m * H + 0.01, -H + 0.008, f"x = {lab}", fontsize=12, ha="left", va="bottom",
                color="0.35", zorder=3.5)
    ax.text(0.0, 1.0, ttl, transform=ax.transAxes, fontsize=17, va="bottom")
    a = dict(ax=ax, pdl=pdl, fill=None)
    a["tot"], = ax.plot([], [], color=SURF, lw=2.2, zorder=4, label=TXT["total"])
    a["prog"], = ax.plot([], [], color=PROG, lw=1.4, ls="--", zorder=5, label=TXT["prog"])
    a["pad"], = ax.plot([], [], color=PADDLE, lw=5, solid_capstyle="butt", zorder=6)
    a["q"] = ax.quiver(XQ, ZQ, np.zeros_like(XQ), np.zeros_like(XQ), angles="xy", scale_units="xy",
                       scale=4.0, width=0.0018, headwidth=4, color="0.25", zorder=3)
    art.append(a)
axes[0].legend(loc="lower right", bbox_to_anchor=(1.0, 0.98), ncol=2, fontsize=13, frameon=False)
axe.set_title(TXT["evan"], loc="left", fontsize=14, pad=8)
axe.set_xlim(0, 3 * H); axe.set_ylim(-1.6, 1.6)
axe.set_xlabel(TXT["xl"], labelpad=0); axe.set_ylabel(TXT["ecm"], labelpad=0)
axe.axhline(0, color="0.7", lw=0.8)
for s_ in ("top", "right"):
    axe.spines[s_].set_visible(False)
xe = x[x <= 3 * H]
EV = []
for p_, c_, lab_ in zip(paddles, (SURF, "#e67e22"), (TXT["lp"], TXT["lf"])):
    ev_ = (p_.eta_tot - p_.eta_p)[: len(xe)] * 100
    axe.plot(xe, np.abs(ev_), color=c_, lw=0.9, ls="--")
    axe.plot(xe, -np.abs(ev_), color=c_, lw=0.9, ls="--")
    ln_, = axe.plot([], [], color=c_, lw=2, label=lab_)
    EV.append((ln_, ev_))
axe.legend(loc="upper right", fontsize=13, frameon=False)
info = "\n\n".join(f.format(G=p_.Ap / (S0 / 2), H=2 * p_.Ap * 100, e0=p_.e0, eh=p_.eh)
                    for f, p_ in zip((TXT["info_p"], TXT["info_f"]), paddles))
fig.text(0.755, 0.32, info, fontsize=13, va="top", color="0.2", linespacing=1.35)


def draw(ph):
    e = np.exp(-1j * ph)
    for a in art:
        p = a["pdl"]
        eta = np.real(p.eta_tot * e)
        xs = p.xi(0.0, ph)
        if a["fill"] is not None:
            a["fill"].remove()
        xb = p.xi(np.array(-H), ph)
        a["fill"], = a["ax"].fill(np.r_[xb, xs, x, XMAX], np.r_[-H, eta[0], eta, -H], color=WATER, lw=0, zorder=2)
        a["tot"].set_data(x, eta)
        a["prog"].set_data(x, np.real(p.eta_p * e))
        zz = np.array([-H, 0.08])
        a["pad"].set_data(p.xi(zz, ph) - 0.012, zz)
        U, V = np.real(p.u * e), np.real(p.w * e)
        mask = ZQ < np.interp(XQ, x, eta) - 0.01
        a["q"].set_UVC(np.where(mask, U, np.nan), np.where(mask, V, np.nan))
    for ln_, ev_ in EV:
        ln_.set_data(xe, np.real(ev_ * e))
    ttxt.set_text(TXT["time"].format((ph / (2 * np.pi)) % 1))


def check():
    for name, p in zip(("piston", "flap"), paddles):
        print(f"{name}: Kh={K * H:.3f} G={p.Ap / (S0 / 2):.4f} Ap={p.Ap * 100:.2f} cm"
              f" evanescent at x=0: {p.e0 * p.Ap:.3f} cm ({p.e0:.1f}%), x=h: {p.eh:.2f}%")
    Kh = K * H
    print("flap G (5-114):", 4 * (np.sinh(Kh) / Kh) * (Kh * np.sinh(Kh) - np.cosh(Kh) + 1) / (np.sinh(2 * Kh) + 2 * Kh))


if __name__ == "__main__":
    sfx = TXT["suffix"]
    check()
    draw(2 * np.pi * 0.2)
    fig.savefig(OUT / f"wavemaker_evanescent_frame{sfx}.png", dpi=150)
    if not ARGS.still:
        writer = FFMpegWriter(fps=FPS, codec="libx264",
                              extra_args=["-pix_fmt", "yuv420p", "-crf", "18", "-preset", "veryfast"])
        phases = np.linspace(0, 2 * np.pi, FRAMES_PER_PERIOD, endpoint=False)
        with writer.saving(fig, str(OUT / f"wavemaker_evanescent{sfx}.mp4"), dpi=150):
            for _ in range(N_PERIODS):
                for ph in phases:
                    draw(ph)
                    writer.grab_frame()
    plt.close(fig)
