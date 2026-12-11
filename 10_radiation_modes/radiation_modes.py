"""Wave radiation by an oscillating rectangular structure: surge, heave and roll (animation).

Produces radiation_modes.mp4 (1920x1080, 30 fps, 20 s) and
radiation_modes_frame.png in the folder of this script.
With --lang zh the labels are in Traditional Chinese and the files end in _zh
(needs a Traditional Chinese font: Noto Sans CJK TC or Microsoft JhengHei).
With --still only the still frame is written.
Needs numpy, scipy, matplotlib and ffmpeg on the PATH.

Book 1 (Fundamental Wave Theory for Ocean Structures), Chapter 8, wave radiation problems.
Linear potential theory, u = -grad Phi, Phi = phi e^{-iwt}, eta = (1/g) dPhi/dt at z = 0,
body motion xi_j = Re{ s_j e^{-iwt} }.
 (a) Surge of a submerged rectangle (Section 8.1, Eqs. 8-1 to 8-52k):
     width 2l = h, top at z = -d1 (d1 = 0.2h), gap below d2 = 0.5h (as Fig. 8-2).
 (b) Heave of a surface-piercing rectangle (Section 8.2, Eqs. 8-53 to 8-118b):
     width 2l = 0.5h, draft d = 0.25h (as Fig. 8-6).
 (c) Roll of the submerged rectangle of (a) about its centre (Section 8.3, Eqs. 8-119 to 8-177),
     positive clockwise in the x-z plane (top towards +x).
Each region is expanded in eigenfunctions (100 evanescent modes, as in the book) and the
regions are matched by orthogonality, as in radiation.py of the book's figures.
Depth h = 1 m, Kh = 2.0 (T = 1.445 s, L = 3.14 m); amplitudes s1 = s2 = 0.1 m, s3 = 0.12 rad.
Checks: radiation damping from the pressure on the body equals the radiated energy flux
(Eq. 8-52k), and the added mass and damping agree with Figs. 8-2, 8-6 and 8-8.
Free-surface elevations are drawn 2 times larger; bodies, motions and depths are to scale.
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
from matplotlib.patches import Polygon

OUT = Path(__file__).resolve().parent
FPS, FRAMES_PER_PERIOD, N_PERIODS = 30, 60, 10
G, RHO = 9.81, 1000.0
H, KH = 1.0, 2.0
NMODE = 100
L_SUB, D1, D2 = 0.5, 0.2, 0.5          # submerged body: half width, depth of top, gap below
L_PRC, DRAFT = 0.25, 0.25              # surface-piercing body: half width, draft
S1, S2, S3 = 0.1, 0.1, 0.12            # surge (m), heave (m), roll (rad)
VEX = 2.0
XMAX = 6.0

ap = argparse.ArgumentParser()
ap.add_argument("--lang", choices=["en", "zh"], default="en")
ap.add_argument("--still", action="store_true")
ARGS = ap.parse_args()
LANG = ARGS.lang
TXT = {
    "en": dict(title="Wave radiation by an oscillating structure: surge, heave and roll (Chapter 8)",
               cond="h = 1 m, Kh = 2.0, T = {T:.3f} s, L = {L:.2f} m; free surface drawn ×2, bodies and motions to scale",
               a="(a) Surge of a submerged body, $s_1$ = 0.1 m (Section 8.1)",
               b="(b) Heave of a surface-piercing body, $s_2$ = 0.1 m (Section 8.2)",
               c="(c) Roll of a submerged body about its centre, $s_3$ = 0.12 rad (Section 8.3)",
               info="radiated wave $a$ = {a:.1f} cm\n$\\mu$ = {mu:.3f}, $\\lambda$ = {la:.3f}",
               pa="Surge (Fig. 8-2)", pb="Heave (Fig. 8-6)", pc="Roll (Fig. 8-8a)",
               mu="added mass $\\mu$", la="damping $\\lambda$", env="envelope",
               xl="$Kh$", time="t / T = {:.2f}", suffix=""),
    "zh": dict(title="結構物運動造波：水平運動、垂直運動與轉動（第 8 章）",
               cond="h = 1 m，Kh = 2.0，T = {T:.3f} s，L = {L:.2f} m；水面放大 2 倍，結構物與運動為真實比例",
               a="(a) 水中結構物水平運動（surge），$s_1$ = 0.1 m（8.1 節）",
               b="(b) 水面結構物垂直運動（heave），$s_2$ = 0.1 m（8.2 節）",
               c="(c) 水中結構物繞中心轉動（roll），$s_3$ = 0.12 rad（8.3 節）",
               info="輻射波振幅 $a$ = {a:.1f} cm\n$\\mu$ = {mu:.3f}，$\\lambda$ = {la:.3f}",
               pa="水平運動（圖 8-2）", pb="垂直運動（圖 8-6）", pc="轉動（圖 8-8a）",
               mu="附加質量 $\\mu$", la="輻射阻尼 $\\lambda$", env="包絡線",
               xl="$Kh$", time="t / T = {:.2f}", suffix="_zh"),
}[LANG]

plt.rcParams.update({"font.size": 15, "savefig.bbox": "standard"})
if LANG == "zh":
    plt.rcParams["font.family"] = ["Noto Sans CJK TC", "Microsoft JhengHei", "DejaVu Sans"]
WATER, SURF, BODY, BED, MU, LA = "#d6eaf8", "#1f618d", "#7f8c8d", "#d5c4a1", "#1f4e9c", "#b22222"

ZG, WG = np.polynomial.legendre.leggauss(400)


def quad(f, a, b):
    z = 0.5 * (b - a) * ZG + 0.5 * (b + a)
    return 0.5 * (b - a) * np.sum(WG * f(z), axis=-1)


def roots_fs(w, h, n):
    """Free surface over a rigid bottom: w^2 = -g k tan(kh); k_0 = -iK."""
    K = brentq(lambda k: G * k * np.tanh(k * h) - w * w, 1e-10, 60 / h + w * w / G * 5)
    ks = [-1j * K] + [brentq(lambda k: w * w + G * k * np.tan(k * h),
                             (m - 0.5) * np.pi / h + 1e-12, m * np.pi / h - 1e-12) for m in range(1, n + 1)]
    return np.array(ks, complex), K


def submerged(w, h, l, d1, d2, n, motion):
    """Sections 8.1 (surge) and 8.3 (roll about the centre). Unit motion amplitude."""
    z0 = -(d1 + (h - d2)) / 2
    k, K = roots_fs(w, h, n); k2, _ = roots_fs(w, d1, n); k4 = np.arange(n + 1) * np.pi / d2
    Z1 = lambda m: (lambda z: np.cos(k[m] * (z + h)))
    Z2 = lambda m: (lambda z: np.cos(k2[m] * (z + d1)))
    Z4 = lambda m: (lambda z: np.cos(k4[m] * (z + h)))
    iw = 1j * w
    if motion == "roll":
        p2 = lambda x, z: -iw * x * (z + G / w ** 2); p2x = lambda x, z: -iw * (z + G / w ** 2)
        p4 = lambda x, z: -iw * (x * (z + h) ** 2 / (2 * d2) - x ** 3 / (6 * d2))
        p4x = lambda x, z: -iw * ((z + h) ** 2 / (2 * d2) - x ** 2 / (2 * d2))
        face = lambda z: iw * (z - z0)
    else:
        p2 = p2x = p4 = p4x = lambda x, z: 0 * z
        face = lambda z: iw + 0 * z
    M = n + 1; idx = lambda b, m: b * M + m
    A = np.zeros((6 * M, 6 * M), complex); R = np.zeros(6 * M, complex); row = 0
    for side, xs in ((-1, -l), (1, l)):
        eb = 0 if side < 0 else 1
        dx = lambda m: (k[m] if side < 0 else -k[m])
        for m in range(M):
            for q in range(M):
                A[row, idx(eb, q)] += quad(lambda z: Z1(q)(z) * Z2(m)(z), -d1, 0)
                c = quad(lambda z: Z2(q)(z) * Z2(m)(z), -d1, 0)
                A[row, idx(2, q)] -= c * np.exp(-k2[q] * (xs + l)); A[row, idx(3, q)] -= c * np.exp(k2[q] * (xs - l))
            R[row] = quad(lambda z: p2(xs, z) * Z2(m)(z), -d1, 0); row += 1
        for m in range(M):
            for q in range(M):
                A[row, idx(eb, q)] += quad(lambda z: Z1(q)(z) * Z4(m)(z), -h, -h + d2)
            c0 = quad(lambda z: Z4(m)(z), -h, -h + d2)
            A[row, idx(4, 0)] -= c0 * xs; A[row, idx(5, 0)] -= c0
            for q in range(1, M):
                c = quad(lambda z: Z4(q)(z) * Z4(m)(z), -h, -h + d2)
                A[row, idx(4, q)] -= c * np.exp(-k4[q] * (xs + l)); A[row, idx(5, q)] -= c * np.exp(k4[q] * (xs - l))
            R[row] = quad(lambda z: p4(xs, z) * Z4(m)(z), -h, -h + d2); row += 1
        for m in range(M):
            A[row, idx(eb, m)] += dx(m) * quad(lambda z: Z1(m)(z) ** 2, -h, 0)
            for q in range(M):
                c = quad(lambda z: Z2(q)(z) * Z1(m)(z), -d1, 0)
                A[row, idx(2, q)] -= c * (-k2[q]) * np.exp(-k2[q] * (xs + l)); A[row, idx(3, q)] -= c * k2[q] * np.exp(k2[q] * (xs - l))
            A[row, idx(4, 0)] -= quad(lambda z: Z1(m)(z), -h, -h + d2)
            for q in range(1, M):
                c = quad(lambda z: Z4(q)(z) * Z1(m)(z), -h, -h + d2)
                A[row, idx(4, q)] -= c * (-k4[q]) * np.exp(-k4[q] * (xs + l)); A[row, idx(5, q)] -= c * k4[q] * np.exp(k4[q] * (xs - l))
            R[row] = (quad(lambda z: p2x(xs, z) * Z1(m)(z), -d1, 0) + quad(lambda z: face(z) * Z1(m)(z), -h + d2, -d1)
                      + quad(lambda z: p4x(xs, z) * Z1(m)(z), -h, -h + d2)); row += 1
    C = np.linalg.solve(A, R)
    B1, A3, A2, B2, A4, B4 = [C[i * M:(i + 1) * M] for i in range(6)]
    phi1 = lambda z: sum(B1[m] * Z1(m)(z) for m in range(M))
    phi3 = lambda z: sum(A3[m] * Z1(m)(z) for m in range(M))
    phi2 = lambda x, z: sum((A2[m] * np.exp(-k2[m] * (x + l)) + B2[m] * np.exp(k2[m] * (x - l))) * Z2(m)(z) for m in range(M)) + p2(x, z)
    phi4 = lambda x: (A4[0] * x + B4[0]) + sum((A4[m] * np.exp(-k4[m] * (x + l)) + B4[m] * np.exp(k4[m] * (x - l))) * Z4(m)(-h + d2)
                                              for m in range(1, M)) + p4(x, -h + d2)
    p = lambda ph: -1j * w * RHO * ph
    zb, zt = -h + d2, -d1
    if motion == "surge":
        F = quad(lambda z: p(phi1(z)), zb, zt) - quad(lambda z: p(phi3(z)), zb, zt)
    else:
        F = (quad(lambda z: p(phi1(z)) * (z - z0), zb, zt) - quad(lambda z: p(phi3(z)) * (z - z0), zb, zt)
             + quad(lambda x: p(phi2(x, -d1)) * x, -l, l) - quad(lambda x: p(phi4(x)) * x, -l, l))

    def eta(x):
        """free-surface elevation per unit motion amplitude (complex)"""
        x = np.asarray(x, float); out = np.zeros(x.shape, complex)
        m1, m3, m2 = x <= -l, x >= l, np.abs(x) < l
        out[m1] = (B1 * np.cos(k * h)) @ np.exp(np.outer(k, x[m1] + l))
        out[m3] = (A3 * np.cos(k * h)) @ np.exp(-np.outer(k, x[m3] - l))
        out[m2] = phi2(x[m2], 0.0)
        return -1j * w / G * out

    a = w * abs(B1[0]) * np.cosh(K * h) / G
    a3 = w * abs(A3[0]) * np.cosh(K * h) / G
    return dict(F=F, a1=a, a3=a3, K=K, eta=eta, z0=z0)


def piercing_heave(w, h, l, d, n):
    """Section 8.2: heave of a surface-piercing rectangle. Unit motion amplitude."""
    hb = h - d; k, K = roots_fs(w, h, n); k2 = np.arange(n + 1) * np.pi / hb; M = n + 1; iw = 1j * w
    Z1 = lambda m: (lambda z: np.cos(k[m] * (z + h))); Z2 = lambda m: (lambda z: np.cos(k2[m] * (z + h)))
    p2 = lambda x, z: iw * ((z + h) ** 2 - x ** 2) / (2 * hb); p2x = lambda x, z: -iw * x / hb
    A = np.zeros((4 * M, 4 * M), complex); R = np.zeros(4 * M, complex); row = 0; idx = lambda b, m: b * M + m
    for side, xs in ((-1, -l), (1, l)):
        eb = 0 if side < 0 else 1; dx = lambda m: (k[m] if side < 0 else -k[m])
        for m in range(M):
            for q in range(M):
                A[row, idx(eb, q)] += quad(lambda z: Z1(q)(z) * Z2(m)(z), -h, -d)
            c0 = quad(lambda z: Z2(m)(z), -h, -d); A[row, idx(2, 0)] -= c0 * xs; A[row, idx(3, 0)] -= c0
            for q in range(1, M):
                c = quad(lambda z: Z2(q)(z) * Z2(m)(z), -h, -d)
                A[row, idx(2, q)] -= c * np.exp(-k2[q] * (xs + l)); A[row, idx(3, q)] -= c * np.exp(k2[q] * (xs - l))
            R[row] = quad(lambda z: p2(xs, z) * Z2(m)(z), -h, -d); row += 1
        for m in range(M):
            A[row, idx(eb, m)] += dx(m) * quad(lambda z: Z1(m)(z) ** 2, -h, 0)
            A[row, idx(2, 0)] -= quad(lambda z: Z1(m)(z), -h, -d)
            for q in range(1, M):
                c = quad(lambda z: Z2(q)(z) * Z1(m)(z), -h, -d)
                A[row, idx(2, q)] -= c * (-k2[q]) * np.exp(-k2[q] * (xs + l)); A[row, idx(3, q)] -= c * k2[q] * np.exp(k2[q] * (xs - l))
            R[row] = quad(lambda z: p2x(xs, z) * Z1(m)(z), -h, -d); row += 1
    C = np.linalg.solve(A, R); B1, A3, A2, B2 = [C[i * M:(i + 1) * M] for i in range(4)]
    phi2 = lambda x: (A2[0] * x + B2[0]) + sum((A2[m] * np.exp(-k2[m] * (x + l)) + B2[m] * np.exp(k2[m] * (x - l))) * Z2(m)(-d)
                                              for m in range(1, M)) + p2(x, -d)
    F = quad(lambda x: -1j * w * RHO * phi2(x), -l, l)

    def eta(x):
        x = np.asarray(x, float); out = np.full(x.shape, np.nan + 0j)
        m1, m3 = x <= -l, x >= l
        out[m1] = (B1 * np.cos(k * h)) @ np.exp(np.outer(k, x[m1] + l))
        out[m3] = (A3 * np.cos(k * h)) @ np.exp(-np.outer(k, x[m3] - l))
        return -1j * w / G * out

    return dict(F=F, a1=w * abs(B1[0]) * np.cosh(K * h) / G, a3=w * abs(A3[0]) * np.cosh(K * h) / G, K=K, eta=eta)


def cg(w, K, h):
    return 0.5 * w / K * (1 + 2 * K * h / np.sinh(2 * K * h))


W = np.sqrt(G * KH / H * np.tanh(KH))
T = 2 * np.pi / W
RS = submerged(W, H, L_SUB, D1, D2, NMODE, "surge")
RH = piercing_heave(W, H, L_PRC, DRAFT, NMODE)
RR = submerged(W, H, L_SUB, D1, D2, NMODE, "roll")
K = RS["K"]; LW = 2 * np.pi / K
SS = 2 * L_SUB * (H - D1 - D2); SH = 2 * L_PRC * DRAFT
NRM = dict(surge=(RHO * SS, RHO * SS * np.sqrt(G / H)), heave=(RHO * SH, RHO * SH * np.sqrt(G / H)),
           roll=(RHO * SS * L_SUB ** 2, RHO * SS * L_SUB ** 2 * np.sqrt(G / H)))


def coef(r, key):
    mu, la = (r["F"] / W ** 2).real, (r["F"] / W).imag
    return mu / NRM[key][0], la / NRM[key][1], la


CO = {key: coef(r, key) for key, r in (("surge", RS), ("heave", RH), ("roll", RR))}

# Kh curves of the book (Figs. 8-2, 8-6, 8-8a; N = 100), recomputed here on a coarse grid
KHC = np.concatenate([np.linspace(0.1, 1.0, 7), np.linspace(1.2, 4.0, 15)])
CURV = {"surge": [], "heave": [], "roll": []}
for kh in KHC:
    w_ = np.sqrt(G * kh / H * np.tanh(kh))
    for key, f in (("surge", lambda: submerged(w_, H, L_SUB, D1, D2, 30, "surge")),
                   ("heave", lambda: piercing_heave(w_, H, L_PRC, DRAFT, 30)),
                   ("roll", lambda: submerged(w_, H, L_SUB, D1, D2, 30, "roll"))):
        r = f(); mu, la = (r["F"] / w_ ** 2).real, (r["F"] / w_).imag
        CURV[key].append((mu / NRM[key][0], la / NRM[key][1]))
CURV = {k_: np.array(v) for k_, v in CURV.items()}

xs = np.linspace(-XMAX, XMAX, 1601)
ETA = dict(surge=RS["eta"](xs) * S1, heave=RH["eta"](xs) * S2, roll=RR["eta"](xs) * S3)
AMP = dict(surge=RS["a1"] * S1, heave=RH["a1"] * S2, roll=RR["a1"] * S3)

fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
fig.text(0.02, 0.975, TXT["title"], fontsize=20, va="top")
fig.text(0.02, 0.918, TXT["cond"].format(T=T, L=LW), fontsize=14, va="top", color="0.25")
ttxt = fig.text(0.98, 0.975, "", fontsize=19, va="top", ha="right")
ZT = 0.42
rows = [0.60, 0.33, 0.06]
axs = [fig.add_axes([0.02, y, 0.72, 0.21]) for y in rows]
axc = [fig.add_axes([0.80, y + 0.035, 0.18, 0.15]) for y in rows]
keys = ("surge", "heave", "roll")
art = {}
for ax, key, lab in zip(axs, keys, (TXT["a"], TXT["b"], TXT["c"])):
    ax.set_aspect("equal", adjustable="box", anchor="W")
    ax.axis("off")
    ax.set_xlim(-XMAX, XMAX); ax.set_ylim(-H - 0.06, ZT)
    ax.text(0, 1.02, lab, transform=ax.transAxes, fontsize=15, va="bottom")
    ax.fill_between([-XMAX, XMAX], -H - 0.06, -H, color=BED, lw=0)
    ax.axhline(0, color="0.6", lw=0.8, ls="--", zorder=1)
    env = np.abs(ETA[key]) * VEX
    ax.plot(xs, env, color="0.45", lw=0.9, ls=":", zorder=3)
    ax.plot(xs, -env, color="0.45", lw=0.9, ls=":", zorder=3)
    mu, la, _ = CO[key]
    ax.text(0.995, 0.05, TXT["info"].format(a=AMP[key] * 100, mu=mu, la=la), transform=ax.transAxes,
            ha="right", va="bottom", fontsize=12.5,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.6", alpha=0.9), zorder=8)
    art[key + "_s"], = ax.plot([], [], color=SURF, lw=2.0, zorder=5)
    art[key + "_s2"], = ax.plot([], [], color=SURF, lw=2.0, zorder=5)
    art[key + "_f"] = None
    art[key + "_b"] = ax.add_patch(Polygon(np.zeros((4, 2)), closed=True, fc=BODY, ec="#34495e", lw=1.5, zorder=6))
axs[0].plot([], [], color="0.45", lw=0.9, ls=":", label=TXT["env"])
axs[0].legend(loc="lower left", bbox_to_anchor=(0.0, 0.0), fontsize=12, framealpha=0.85, edgecolor="none")
for ax, key, lab in zip(axc, keys, (TXT["pa"], TXT["pb"], TXT["pc"])):
    cv = CURV[key]
    ax.plot(KHC, cv[:, 0], color=MU, lw=1.6, label=TXT["mu"])
    ax.plot(KHC, cv[:, 1], color=LA, lw=1.6, ls="--", label=TXT["la"])
    mu, la, _ = CO[key]
    ax.plot([KH], [mu], "o", color=MU, ms=6); ax.plot([KH], [la], "o", color=LA, ms=6)
    ax.axvline(KH, color="0.6", lw=0.8, ls=":")
    ax.set_xlim(0, 4); ax.set_ylim(0, None)
    ax.set_title(lab, fontsize=13, loc="left")
    ax.tick_params(labelsize=11)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
axc[2].set_xlabel(TXT["xl"], fontsize=12, labelpad=0)
axc[0].legend(loc="upper right", fontsize=10.5, frameon=False, bbox_to_anchor=(1.05, 1.18))


def body(key, ph):
    e = np.exp(-1j * ph)
    if key == "surge":
        xi = np.real(S1 * e)
        return np.array([[-L_SUB + xi, -H + D2], [L_SUB + xi, -H + D2], [L_SUB + xi, -D1], [-L_SUB + xi, -D1]])
    if key == "heave":
        zt = np.real(S2 * e)
        return np.array([[-L_PRC, -DRAFT + zt], [L_PRC, -DRAFT + zt], [L_PRC, 0.25 + zt], [-L_PRC, 0.25 + zt]])
    th = np.real(S3 * e); z0 = RR["z0"]
    P = np.array([[-L_SUB, -H + D2], [L_SUB, -H + D2], [L_SUB, -D1], [-L_SUB, -D1]])
    xr, zr = P[:, 0], P[:, 1] - z0
    return np.c_[xr * np.cos(th) + zr * np.sin(th), z0 - xr * np.sin(th) + zr * np.cos(th)]


def draw(ph):
    e = np.exp(-1j * ph)
    for ax, key in zip(axs, keys):
        s = np.real(ETA[key] * e) * VEX
        if art[key + "_f"] is not None:
            art[key + "_f"].remove()
        if key == "heave":
            m1, m3 = xs <= -L_PRC, xs >= L_PRC
            art[key + "_s"].set_data(xs[m1], s[m1]); art[key + "_s2"].set_data(xs[m3], s[m3])
            art[key + "_f"] = ax.fill_between(xs, -H, np.where(np.isnan(s), 0.0, s), color=WATER, lw=0, zorder=2)
        else:
            art[key + "_s"].set_data(xs, s)
            art[key + "_f"] = ax.fill_between(xs, -H, s, color=WATER, lw=0, zorder=2)
        art[key + "_b"].set_xy(body(key, ph))
    ttxt.set_text(TXT["time"].format((ph / (2 * np.pi)) % 1))


def check():
    print(f"w={W:.4f} rad/s  T={T:.4f} s  L={LW:.3f} m  K={K:.4f}")
    for key, r, s in (("surge", RS, S1), ("heave", RH, S2), ("roll", RR, S3)):
        mu, la, la_dim = CO[key]
        flux = RHO * G * cg(W, r["K"], H) * (r["a1"] ** 2 + r["a3"] ** 2) / W ** 2      # Eq. (8-52k), unit motion
        print(f"{key:5s}: mu={mu:.4f} lambda={la:.4f}  energy check lambda/flux={la_dim / flux:.8f}  "
              f"a/s={r['a1']:.4f} (left) {r['a3']:.4f} (right)  radiated a={AMP[key] * 100:.2f} cm")
    # far field: |eta| at x = +-XMAX equals the progressive amplitude
    for key in keys:
        print(f"{key:5s}: |eta(+-{XMAX:.0f} m)| = {abs(ETA[key][0]) * 100:.3f}, {abs(ETA[key][-1]) * 100:.3f} cm")


if __name__ == "__main__":
    sfx = TXT["suffix"]
    check()
    draw(2 * np.pi * 0.15)
    fig.savefig(OUT / f"radiation_modes_frame{sfx}.png", dpi=150)
    if not ARGS.still:
        writer = FFMpegWriter(fps=FPS, codec="libx264",
                              extra_args=["-pix_fmt", "yuv420p", "-crf", "18", "-preset", "veryfast"])
        phases = np.linspace(0, 2 * np.pi, FRAMES_PER_PERIOD, endpoint=False)
        with writer.saving(fig, str(OUT / f"radiation_modes{sfx}.mp4"), dpi=150):
            for _ in range(N_PERIODS):
                for ph in phases:
                    draw(ph)
                    writer.grab_frame()
    plt.close(fig)
