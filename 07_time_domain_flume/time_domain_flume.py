"""Time-domain wave generation in a flume: wavemaker, bottom displacement and inflow (animation).

Produces time_domain_flume.mp4 (1920x1080, 30 fps, 20 s) and
time_domain_flume_frame.png in the folder of this script.
With --lang zh the labels are in Traditional Chinese and the files end in _zh
(needs a Traditional Chinese font: Noto Sans CJK TC or Microsoft JhengHei).
With --still only the still frame is written.
Needs numpy, matplotlib and ffmpeg on the PATH.

Book 1 (Fundamental Wave Theory for Ocean Structures), Chapter 12. Linear potential
theory in a flume 0 < x < l of depth h with reflecting ends, water initially at rest;
cosine series with w_n = n pi / l and k_n^2 = g w_n tanh(w_n h). Each panel runs on
its own clock:
 (a) Piston wavemaker, conditions of Fig. 12-14: h = 0.5 m, T = 1.5 s, stroke
     s0 = 0.1 m, l = 400 m; t = 0-25 s. Sudden start, Eq. (12-29), compared with a
     start ramped over three periods, R(t) = [1 - cos(pi t / 3T)]/2, from the
     Duhamel integral (12-73). The dashed line is the group-velocity front cg t.
 (b) Bottom displacement (tsunami-like), Eqs. (12-44a,b), conditions of Fig. 12-6:
     h = 100 m, l = 3000 m, a 20 m wide piece of bottom raised 10 m in t_f = 5 s;
     t = 0-45 s.
 (c) Inflow at the end of the flume (undular bore), Eq. (12-72), conditions of
     Figs. 12-12 and 12-13: h = 3 m, l = 100 m, inflow velocity u = 1 m/s; t = 0-16 s.
g = 9.8 m/s^2 as in the book's figures.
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
FPS, DURATION = 30, 20.0
NF = int(FPS * DURATION)
G = 9.8

ap = argparse.ArgumentParser()
ap.add_argument("--lang", choices=["en", "zh"], default="en")
ap.add_argument("--still", action="store_true")
ARGS = ap.parse_args()
LANG = ARGS.lang
TXT = {
    "en": dict(title="Time-domain wave generation in a flume (linear theory, Chapter 12)",
               a="(a) Piston wavemaker started from rest  (h = 0.5 m, T = 1.5 s, s₀ = 0.1 m; Eqs. 12-29, 12-73)",
               b="(b) Bottom raised 10 m over a 20 m width in 5 s  (h = 100 m, flume 3000 m; Eq. 12-44)",
               c="(c) Inflow u = 1 m/s at the end of the flume: undular bore  (h = 3 m, flume 100 m; Eq. 12-72)",
               sudden="sudden start", ramp="ramped over 3T", front="front $c_g t$",
               paddle="paddle (×20)", bottom="moving bottom", inflow="inflow",
               xl="x (m)", eta="η (m)", suffix=""),
    "zh": dict(title="斷面水槽的時間領域造波（線性理論，第 12 章）",
               a="(a) 直推式造波板由靜止開始造波（h = 0.5 m，T = 1.5 s，s₀ = 0.1 m；式 12-29、12-73）",
               b="(b) 底床 20 m 寬的一段在 5 秒內抬升 10 m（h = 100 m，水槽長 3000 m；式 12-44）",
               c="(c) 水槽端點入流 u = 1 m/s 形成波狀湧潮（h = 3 m，水槽長 100 m；式 12-72）",
               sudden="突然起動", ramp="三個週期漸增", front="波前 $c_g t$",
               paddle="造波板（×20）", bottom="底床抬升", inflow="入流",
               xl="x (m)", eta="η (m)", suffix="_zh"),
}[LANG]

plt.rcParams.update({"font.size": 15, "savefig.bbox": "standard",
                     "axes.spines.top": False, "axes.spines.right": False})
if LANG == "zh":
    plt.rcParams["font.family"] = ["Noto Sans CJK TC", "Microsoft JhengHei", "DejaVu Sans"]
C1, C2, CF = "#1f4e9c", "#c0392b", "0.45"


def modes(ell, h, N):
    wn = np.arange(1, N + 1) * np.pi / ell
    return wn, np.sqrt(G * wn * np.tanh(wn * h))


def disp(w, h):
    kh = w * w * h / G
    for _ in range(200):
        kh = w * w * h / G / np.tanh(kh)
    return kh / h


# ---------------- (a) piston wavemaker ----------------
HA, TA, S0, LA, NA = 0.5, 1.5, 0.1, 400.0, 8000
WA = 2 * np.pi / TA
TA_END = 25.0
xa = np.linspace(0, 40, 801)
wna, kna = modes(LA, HA, NA)
Ka = disp(WA, HA)
CGA = 0.5 * WA / Ka * (1 + 2 * Ka * HA / np.sinh(2 * Ka * HA))
Ca = np.cos(np.outer(xa, wna))


def eta_1229(t):
    """Eq. (12-29), sudden start"""
    c = WA ** 2 * S0 / (G * LA) * kna ** 2 / (wna ** 2 * (WA ** 2 - kna ** 2)) * (np.cos(kna * t) - np.cos(WA * t))
    return S0 * HA / (2 * LA) * (1 - np.cos(WA * t)) + Ca @ c


def xi_ramp(t):
    R = 0.5 * (1 - np.cos(np.pi * t / (3 * TA))) if t < 3 * TA else 1.0
    return -(S0 / 2) * R * np.cos(WA * t)


def xi_ramp_dot(t):
    if t < 3 * TA:
        R = 0.5 * (1 - np.cos(np.pi * t / (3 * TA)))
        dR = 0.5 * np.pi / (3 * TA) * np.sin(np.pi * t / (3 * TA))
    else:
        R, dR = 1.0, 0.0
    return -(S0 / 2) * (dR * np.cos(WA * t) - R * WA * np.sin(WA * t))


def duhamel_snapshots(times, xdot, dt=0.002):
    """Eq. (12-73): eta_n(t) = k_n^2/(g w_n^2) int_0^t cos k_n(t - tau) xi'(tau) dtau,
    marched with the trapezoidal rule; returns the mode amplitudes at the given times."""
    J = np.zeros(NA, complex)
    e = np.ones(NA, complex)
    step = np.exp(-1j * kna * dt)
    f_prev = xdot(0.0)
    out, ti = {}, 0
    times = sorted(times)
    n = 0
    while ti < len(times):
        if n * dt >= times[ti] - 1e-9:
            t = n * dt
            out[times[ti]] = kna ** 2 / (G * wna ** 2) * np.real(np.exp(1j * kna * t) * J)
            ti += 1
            continue
        e_new = e * step
        f_new = xdot((n + 1) * dt)
        J += 0.5 * dt * (e * f_prev + e_new * f_new)
        e, f_prev = e_new, f_new
        n += 1
    return out


# ---------------- (b) bottom displacement ----------------
HB, LB, AB, SB, TFB, NB = 100.0, 3000.0, 20.0, 10.0, 5.0, 6000
TB_END = 45.0
xb = np.linspace(0, LB, 1501)
wnb, knb = modes(LB, HB, NB)
Cb = np.cos(np.outer(xb, wnb))
BASE_B = (1 / (knb * wnb)) / np.cosh(wnb * HB) * np.cos(wnb * LB / 2) * np.sin(AB * wnb / 2)


def eta_bottom(t):
    """Eqs. (12-44a,b)"""
    if t <= TFB:
        c = 4 * SB / (LB * TFB) * BASE_B * np.sin(knb * t)
        e0 = AB * SB / (LB * TFB) * t
    else:
        c = 8 * SB / (LB * TFB) * BASE_B * np.sin(knb * TFB / 2) * np.cos(knb * t - knb * TFB / 2)
        e0 = AB * SB / LB
    return e0 + Cb @ c


# ---------------- (c) inflow ----------------
HC, LC, UC, NC = 3.0, 100.0, 1.0, 20000
TC_END = 16.0
xc = np.linspace(0, LC, 801)
wnc, knc = modes(LC, HC, NC)
Cc = np.cos(np.outer(xc, wnc)).astype(np.float32)


def eta_inflow(t):
    """Eq. (12-72)"""
    c = (2 / (G * LC) * knc * np.sin(knc * t) / wnc ** 2).astype(np.float32)
    return UC * (HC * t / LC + Cc @ c)


# ---------------- figure ----------------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
fig.text(0.02, 0.975, TXT["title"], fontsize=21, va="top")
axa = fig.add_axes([0.07, 0.665, 0.80, 0.20])
axb = fig.add_axes([0.07, 0.375, 0.80, 0.18])
axc = fig.add_axes([0.07, 0.085, 0.80, 0.18])
for ax, ttl in ((axa, TXT["a"]), (axb, TXT["b"]), (axc, TXT["c"])):
    ax.set_title(ttl, loc="left", fontsize=15, pad=6)
    ax.axhline(0, color="0.7", lw=0.8, ls="--", zorder=0)
    ax.set_ylabel(TXT["eta"])
axa.set_xlim(-2.5, 40); axa.set_ylim(-0.1, 0.14)
axb.set_xlim(0, LB); axb.set_ylim(-0.4, 0.8)
axc.set_xlim(0, LC); axc.set_ylim(-0.1, 0.85)
for ax in (axa, axb, axc):
    ax.text(1.04, -0.04, TXT["xl"], transform=ax.transAxes, fontsize=14, ha="left", va="top")

la_s, = axa.plot([], [], color=C1, lw=1.6, label=TXT["sudden"])
la_r, = axa.plot([], [], color=C2, lw=1.6, label=TXT["ramp"])
fr = axa.axvline(0, color=CF, lw=1.2, ls=":", label=TXT["front"])
pad, = axa.plot([], [], color="k", lw=4, solid_capstyle="butt", label=TXT["paddle"])
axa.legend(loc="upper right", ncol=4, fontsize=13, frameon=False, bbox_to_anchor=(1.0, 1.04))
lb, = axb.plot([], [], color=C1, lw=1.6)
bot = axb.add_patch(plt.Rectangle((LB / 2 - 3 * AB, -0.4), 6 * AB, 0.0, color="#8d6e63", lw=0))
axb.text(LB / 2 + 80, -0.36, TXT["bottom"], fontsize=13, color="#5d4037", va="bottom")
lc, = axc.plot([], [], color=C1, lw=1.6)
axc.annotate("", xy=(6, 0.25), xytext=(0.3, 0.25), arrowprops=dict(arrowstyle="-|>", lw=2, color="k"))
axc.text(6.5, 0.25, f"{TXT['inflow']} u = 1 m/s", fontsize=13, va="center")
tx = {ax: fig.text(0.885, 0, "", fontsize=17, va="center") for ax in (axa, axb, axc)}
for ax in tx:
    p = ax.get_position()
    tx[ax].set_y(p.y0 + 0.5 * p.height)

frac = np.arange(NF) / (NF - 1)
TA_LIST = [round(TA_END * f, 6) for f in frac]


def draw(i, ramp_modes):
    f = frac[i]
    ta, tb, tc = TA_END * f, TB_END * f, TC_END * f
    la_s.set_data(xa, eta_1229(ta))
    ea = HA / LA * (xi_ramp(ta) - xi_ramp(0.0)) + (2 / LA) * (Ca @ ramp_modes[TA_LIST[i]])
    la_r.set_data(xa, ea)
    fr.set_xdata([CGA * ta, CGA * ta])
    xp = -(S0 / 2) * np.cos(WA * ta) * 20 - 1.2 if ta > 0 else -1.2 - S0 / 2 * 20
    pad.set_data([xp, xp], [-0.1, 0.1])
    lb.set_data(xb, eta_bottom(tb))
    bot.set_height(0.12 * min(tb / TFB, 1.0))
    lc.set_data(xc, eta_inflow(tc))
    tx[axa].set_text(f"t = {ta:5.1f} s")
    tx[axb].set_text(f"t = {tb:5.1f} s")
    tx[axc].set_text(f"t = {tc:5.1f} s")


def check(ramp_modes):
    # Duhamel integral with a sudden start must reproduce Eq. (12-29)
    xs = lambda t: (S0 / 2) * WA * np.sin(WA * t)
    m = duhamel_snapshots([15.0], xs)[15.0]
    e_d = HA / LA * (-(S0 / 2) * np.cos(WA * 15.0) + S0 / 2) + (2 / LA) * (Ca @ m)
    print(f"(a) Kh={Ka * HA:.3f} L={2 * np.pi / Ka:.3f} cg={CGA:.3f};"
          f" max|Duhamel(sudden) - (12-29)| at t=15 s: {np.abs(e_d - eta_1229(15.0)).max():.2e} m")
    for t in (4.2, 10.6, 29.0):
        e = eta_bottom(t)
        print(f"(b) t={t:5.1f} s  max {e.max():.3f}  min {e.min():.3f} m")
    for t in (2.0, 8.0):
        e = eta_inflow(t)
        print(f"(c) t={t:4.1f} s  max {e.max():.3f}  eta(0) {e[0]:.3f} m")


if __name__ == "__main__":
    sfx = TXT["suffix"]
    ramp_modes = duhamel_snapshots(TA_LIST, xi_ramp_dot)
    check(ramp_modes)
    i_still = int(0.6 * (NF - 1))
    draw(i_still, ramp_modes)
    fig.savefig(OUT / f"time_domain_flume_frame{sfx}.png", dpi=150)
    if not ARGS.still:
        writer = FFMpegWriter(fps=FPS, codec="libx264",
                              extra_args=["-pix_fmt", "yuv420p", "-crf", "18", "-preset", "veryfast"])
        with writer.saving(fig, str(OUT / f"time_domain_flume{sfx}.mp4"), dpi=150):
            for i in range(NF):
                draw(i, ramp_modes)
                writer.grab_frame()
    plt.close(fig)
