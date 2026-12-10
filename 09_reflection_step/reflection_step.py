"""Standing wave at a vertical wall, and reflection and transmission at a step (animation).

Produces reflection_step.mp4 (1920x1080, 30 fps, 20 s) and
reflection_step_frame.png in the folder of this script.
With --lang zh the labels are in Traditional Chinese and the files end in _zh
(needs a Traditional Chinese font: Noto Sans CJK TC or Microsoft JhengHei).
With --still only the still frame is written.
Needs numpy, scipy, matplotlib and ffmpeg on the PATH.

Book 1 (Fundamental Wave Theory for Ocean Structures), Chapter 6.
Conditions of Fig. 6-9 (Massel, 1983): incident amplitude A = 0.02 m, depth h = 0.8 m,
depth over the step d = 0.15 m; frequency w sqrt(d/g) = 0.6 (T = 1.295 s).
 (a) Full reflection at a vertical wall, Eq. (6-15): eta = eta_I + eta_R = 2A cos(Kx) e^{-iwt},
     nodes stay at the still-water level, antinodes move 2A.
 (b) Waves propagating onto the step, Eqs. (6-23) to (6-47): eigenfunction expansion with
     40 evanescent modes in each region, matched at x = 0 (equal velocity projected on the
     region-1 modes, equal pressure on the region-2 modes). Reflected and transmitted
     waves include the evanescent modes; Kr, Kt and the energy balance
     Kr^2 + (cg2/cg1) Kt^2 = 1 are printed.
 (c) Kr and Kt versus w sqrt(d/g) (as Fig. 6-9), with the frequency of (b) marked.
Free-surface elevations are drawn 5 times larger than the depths; the depths are to scale.
One period is shown in 2 s and repeated 10 times.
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
G = 9.81
A, H1, H2, WND = 0.02, 0.8, 0.15, 0.6
NEV = 40
VEX = 5.0                                    # vertical exaggeration of eta

ap = argparse.ArgumentParser()
ap.add_argument("--lang", choices=["en", "zh"], default="en")
ap.add_argument("--still", action="store_true")
ARGS = ap.parse_args()
LANG = ARGS.lang
TXT = {
    "en": dict(title="Wave reflection: standing wave at a wall and waves passing a step (Chapter 6)",
               cond="incident amplitude A = 0.02 m, h = 0.8 m, T = {T:.3f} s ($\\omega\\sqrt{{d/g}}$ = 0.6); free surface drawn ×5, depths to scale",
               a="(a) Full reflection at a vertical wall: standing wave, Eq. (6-15)",
               b="(b) Waves propagating onto a step (d = 0.15 m), Eqs. (6-23)–(6-47)",
               c="(c) Reflection and transmission\ncoefficients (as Fig. 6-9)",
               inc="incident wave", refl="reflected wave", tot="free surface", env="envelope",
               node="node", anti="antinode", wall="wall",
               info="K_r = {Kr:.3f}, K_t = {Kt:.3f}\nK_r² + (c_g2/c_g1) K_t² = {E:.6f}",
               xl="x (m)", wd=r"$\omega\sqrt{d/g}$", time="t / T = {:.2f}", suffix=""),
    "zh": dict(title="波浪反射：直立壁前的駐波與波浪通過台階（第 6 章）",
               cond="入射波振幅 A = 0.02 m，h = 0.8 m，T = {T:.3f} s（$\\omega\\sqrt{{d/g}}$ = 0.6）；水面放大 5 倍，水深為真實比例",
               a="(a) 直立壁全反射形成駐波，式 (6-15)",
               b="(b) 波浪通過台階（台階上水深 d = 0.15 m），式 (6-23)～(6-47)",
               c="(c) 反射率與透過率\n（同圖 6-9）",
               inc="入射波", refl="反射波", tot="水面", env="包絡線",
               node="節點", anti="腹點", wall="直立壁",
               info="K_r = {Kr:.3f}，K_t = {Kt:.3f}\nK_r² + (c_g2/c_g1) K_t² = {E:.6f}",
               xl="x (m)", wd=r"$\omega\sqrt{d/g}$", time="t / T = {:.2f}", suffix="_zh"),
}[LANG]

plt.rcParams.update({"font.size": 15, "savefig.bbox": "standard"})
if LANG == "zh":
    plt.rcParams["font.family"] = ["Noto Sans CJK TC", "Microsoft JhengHei", "DejaVu Sans"]
WATER, SURF, INC, REF, BED = "#d6eaf8", "#1f618d", "#c0392b", "#27ae60", "#d5c4a1"


def roots(w, h, N):
    K = brentq(lambda k: G * k * np.tanh(k * h) - w * w, 1e-9, 50 / h + w * w / G * 5)
    kn = [brentq(lambda k: w * w + G * k * np.tan(k * h), (n - 0.5) * np.pi / h + 1e-12, n * np.pi / h - 1e-12)
          for n in range(1, N + 1)]
    return np.array([-1j * K] + kn, complex), K


ZG, WG = np.polynomial.legendre.leggauss(400)


def integ(f, a, b):
    z = 0.5 * (b - a) * ZG + 0.5 * (b + a)
    return 0.5 * (b - a) * np.sum(WG * f(z))


def solve_step(w, h1, h2, N):
    """Same matching as figures/ch06/step_rt.py; returns the coefficients as well."""
    k1, K1 = roots(w, h1, N)
    k2, K2 = roots(w, h2, N)
    M = N + 1
    Am = np.zeros((2 * M, 2 * M), complex)
    rhs = np.zeros(2 * M, complex)
    f1 = lambda n: (lambda z: np.cos(k1[n] * (z + h1)))
    f2 = lambda n: (lambda z: np.cos(k2[n] * (z + h2)))
    for m in range(M):
        Am[m, m] = k1[m] * integ(lambda z: f1(m)(z) ** 2, -h1, 0)
        for n in range(M):
            Am[m, M + n] = k2[n] * integ(lambda z: f2(n)(z) * f1(m)(z), -h2, 0)
        rhs[m] = k1[0] * integ(lambda z: f1(0)(z) * f1(m)(z), -h1, 0)
        for n in range(M):
            Am[M + m, n] = integ(lambda z: f1(n)(z) * f2(m)(z), -h2, 0)
        Am[M + m, M + m] = -integ(lambda z: f2(m)(z) ** 2, -h2, 0)
        rhs[M + m] = -integ(lambda z: f1(0)(z) * f2(m)(z), -h2, 0)
    C = np.linalg.solve(Am, rhs)
    cg = lambda K, h: 0.5 * w / K * (1 + 2 * K * h / np.sinh(2 * K * h))
    Kr = abs(C[0])
    Kt = abs(C[M]) * np.cosh(K2 * h2) / np.cosh(K1 * h1)
    E = Kr ** 2 + Kt ** 2 * cg(K2, h2) / cg(K1, h1)
    return dict(k1=k1, k2=k2, K1=K1, K2=K2, C1=C[:M], C2=C[M:], Kr=Kr, Kt=Kt, E=E)


W = WND * np.sqrt(G / H2)
T = 2 * np.pi / W
S = solve_step(W, H1, H2, NEV)
K1, K2 = S["K1"], S["K2"]
L1, L2 = 2 * np.pi / K1, 2 * np.pi / K2
norm = A / np.cosh(K1 * H1)                    # incident wave: amplitude A
# (b) complex free-surface amplitudes (eta = Re{ eta_hat e^{-iwt} }; the common factor -iw/g is absorbed in norm)
xb1 = np.linspace(-2.2 * L1, 0, 700)
xb2 = np.linspace(0, 3.6 * L2 / 1.0, 500)
xb2 = xb2[xb2 <= 2.6]
eI = norm * np.cosh(K1 * H1) * np.exp(1j * K1 * xb1)
eR = norm * (S["C1"] * np.cos(S["k1"] * H1)) @ np.exp(np.outer(S["k1"], xb1))
eT = norm * (S["C2"] * np.cos(S["k2"] * H2)) @ np.exp(-np.outer(S["k2"], xb2))
eRp = norm * S["C1"][0] * np.cosh(K1 * H1) * np.exp(-1j * K1 * xb1)      # reflected progressive part
# (a) standing wave at a wall at x = 0
xa = np.linspace(-2.2 * L1, 0, 700)

fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
fig.text(0.02, 0.975, TXT["title"], fontsize=20, va="top")
fig.text(0.02, 0.918, TXT["cond"].format(T=T), fontsize=14, va="top", color="0.25")
ttxt = fig.text(0.98, 0.975, "", fontsize=19, va="top", ha="right")
axa = fig.add_axes([0.03, 0.53, 0.94, 0.30])
axb = fig.add_axes([0.03, 0.08, 0.64, 0.36])
axc = fig.add_axes([0.73, 0.10, 0.25, 0.26])
ZT = 0.2
axa.set_aspect("equal", adjustable="box", anchor="W")
axb.set_aspect("equal", adjustable="box", anchor="NW")
for ax in (axa, axb):
    ax.axis("off")
axa.set_xlim(-2.2 * L1 - 0.05, 0.35); axa.set_ylim(-H1 - 0.06, ZT)
axb.set_xlim(-2.2 * L1 - 0.05, 2.65); axb.set_ylim(-H1 - 0.06, ZT)
axa.text(0, 1.0, TXT["a"], transform=axa.transAxes, fontsize=16, va="bottom")
axb.text(0, 1.0, TXT["b"], transform=axb.transAxes, fontsize=16, va="bottom")
# geometry
axa.fill_between([-2.2 * L1 - 0.05, 0], -H1 - 0.06, -H1, color=BED, lw=0)
axa.fill_between([0, 0.35], -H1 - 0.06, ZT, color=BED, lw=0)
axa.plot([0, 0], [-H1, ZT], color="#7d6608", lw=2)
axa.text(0.04, ZT - 0.02, TXT["wall"], fontsize=13, va="top")
axb.fill_between([-2.2 * L1 - 0.05, 0], -H1 - 0.06, -H1, color=BED, lw=0)
axb.fill_between([0, 2.65], -H1 - 0.06, -H2, color=BED, lw=0)
axb.plot([-2.2 * L1 - 0.05, 0, 0, 2.65], [-H1, -H1, -H2, -H2], color="#7d6608", lw=1.4)
for ax in (axa, axb):
    ax.axhline(0, color="0.6", lw=0.8, ls="--", zorder=1)
# nodes and antinodes in (a)
for n in range(5):
    xn = -(n + 0.5) * L1 / 2
    if xn > -2.2 * L1:
        axa.plot([xn], [0], "o", ms=7, mfc="white", mec="k", zorder=6)
    xa_ = -n * L1 / 2
    axa.plot([xa_], [0], "s", ms=6, mfc="k", mec="k", zorder=6)
axa.plot([], [], "o", ms=7, mfc="white", mec="k", label=TXT["node"])
axa.plot([], [], "s", ms=6, mfc="k", mec="k", label=TXT["anti"])
# envelope in (b)
env1 = np.abs(eI + eR) * VEX
env2 = np.abs(eT) * VEX
for xx, ee in ((xb1, env1), (xb2, env2)):
    axb.plot(xx, ee, color="0.45", lw=0.9, ls=":")
    axb.plot(xx, -ee, color="0.45", lw=0.9, ls=":")
axb.plot([], [], color="0.45", lw=0.9, ls=":", label=TXT["env"])
art = {}
art["a_inc"], = axa.plot([], [], color=INC, lw=1.3, ls="--", label=TXT["inc"], zorder=4)
art["a_ref"], = axa.plot([], [], color=REF, lw=1.3, ls="--", label=TXT["refl"], zorder=4)
art["a_tot"], = axa.plot([], [], color=SURF, lw=2.2, label=TXT["tot"], zorder=5)
art["b_inc"], = axb.plot([], [], color=INC, lw=1.2, ls="--", zorder=4)
art["b_tot1"], = axb.plot([], [], color=SURF, lw=2.2, zorder=5)
art["b_tot2"], = axb.plot([], [], color=SURF, lw=2.2, zorder=5)
art["fa"] = art["fb1"] = art["fb2"] = None
axa.legend(loc="lower left", bbox_to_anchor=(0.01, 0.06), ncol=5, fontsize=13, framealpha=0.85, edgecolor="none")
axb.legend(loc="lower left", bbox_to_anchor=(0.01, 0.04), fontsize=13, framealpha=0.85, edgecolor="none")
axb.text(1.0, -0.06, TXT["info"].format(Kr=S["Kr"], Kt=S["Kt"], E=S["E"]).replace("K_r", "$K_r$")
         .replace("K_t", "$K_t$").replace("c_g2", "$c_{g2}$").replace("c_g1", "$c_{g1}$"),
         transform=axb.transAxes, ha="right", va="top", fontsize=13,
         bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.6", alpha=0.9), zorder=7)
# (c) Kr, Kt curve
wd = np.linspace(0.02, 1.2, 90)
RT = np.array([[solve_step(v * np.sqrt(G / H2), H1, H2, NEV)[k] for k in ("Kr", "Kt")] for v in wd])
axc.plot(wd, RT[:, 1], color=SURF, lw=1.8, label="$K_t$")
axc.plot(wd, RT[:, 0], color=INC, lw=1.8, label="$K_r$")
axc.plot([WND, WND], [S["Kr"], S["Kt"]], color="0.5", lw=0.8, ls=":")
axc.plot([WND], [S["Kt"]], "o", color=SURF, ms=7)
axc.plot([WND], [S["Kr"]], "o", color=INC, ms=7)
axc.set_xlim(0, 1.2); axc.set_ylim(0, 1.5)
axc.set_xlabel(TXT["wd"], labelpad=0)
axc.set_title(TXT["c"], loc="left", fontsize=14)
axc.legend(loc="upper right", fontsize=13, frameon=False)
for s_ in ("top", "right"):
    axc.spines[s_].set_visible(False)


def draw(ph):
    e = np.exp(-1j * ph)
    ia = np.real(A * np.exp(1j * K1 * xa) * e) * VEX
    ra = np.real(A * np.exp(-1j * K1 * xa) * e) * VEX
    ta = ia + ra
    art["a_inc"].set_data(xa, ia)
    art["a_ref"].set_data(xa, ra)
    art["a_tot"].set_data(xa, ta)
    t1 = np.real((eI + eR) * e) * VEX
    t2 = np.real(eT * e) * VEX
    art["b_inc"].set_data(xb1, np.real(eI * e) * VEX)
    art["b_tot1"].set_data(xb1, t1)
    art["b_tot2"].set_data(xb2, t2)
    for key in ("fa", "fb1", "fb2"):
        if art[key] is not None:
            art[key].remove()
    art["fa"] = axa.fill_between(xa, -H1, ta, color=WATER, lw=0, zorder=2)
    art["fb1"] = axb.fill_between(xb1, -H1, t1, color=WATER, lw=0, zorder=2)
    art["fb2"] = axb.fill_between(xb2, -H2, t2, color=WATER, lw=0, zorder=2)
    ttxt.set_text(TXT["time"].format((ph / (2 * np.pi)) % 1))


def check():
    print(f"w={W:.4f} rad/s T={T:.4f} s  L1={L1:.3f} m  L2={L2:.3f} m")
    print(f"Kr={S['Kr']:.4f} Kt={S['Kt']:.4f} energy={S['E']:.10f}")
    # continuity of the free surface at the step corner
    print(f"|eta1(0)| = {abs(eI[-1] + eR[-1]):.5f}  |eta2(0)| = {abs(eT[0]):.5f} m")
    print("reflected progressive amplitude / A =", abs(eRp[0]) / A)


if __name__ == "__main__":
    sfx = TXT["suffix"]
    check()
    draw(2 * np.pi * 0.15)
    fig.savefig(OUT / f"reflection_step_frame{sfx}.png", dpi=150)
    if not ARGS.still:
        writer = FFMpegWriter(fps=FPS, codec="libx264",
                              extra_args=["-pix_fmt", "yuv420p", "-crf", "18", "-preset", "veryfast"])
        phases = np.linspace(0, 2 * np.pi, FRAMES_PER_PERIOD, endpoint=False)
        with writer.saving(fig, str(OUT / f"reflection_step{sfx}.mp4"), dpi=150):
            for _ in range(N_PERIODS):
                for ph in phases:
                    draw(ph)
                    writer.grab_frame()
    plt.close(fig)
