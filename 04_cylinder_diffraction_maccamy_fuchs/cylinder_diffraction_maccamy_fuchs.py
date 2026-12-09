"""Wave diffraction around a vertical circular cylinder, MacCamy-Fuchs theory (animation).

Produces cylinder_diffraction_maccamy_fuchs.mp4 (1920x1080, 30 fps, 20 s) and
cylinder_diffraction_maccamy_fuchs_frame.png in the folder of this script.
With --lang zh the labels are in Traditional Chinese and the files end in _zh.
With --still only the frame is saved. Needs numpy, scipy, matplotlib and ffmpeg.

Conditions of Lee, Fundamental Wave Theory for Ocean Structures, Chapter 7 (Figs. 7-3, 7-4):
D = 1 m, h = 0.35 m, T = 1.0 s, incident amplitude A = 0.03 m, incident wave towards +x,
eta_I = A exp(iKx) exp(-i w t). Total free surface (MacCamy and Fuchs, 1954):
  eta = A sum_m eps_m i^m [J_m(Kr) - J_m'(Ka)/H_m'(Ka) H_m(Kr)] cos(m theta) exp(-i w t),
eps_0 = 1, eps_m = 2. One period (60 frames) is computed and repeated 10 times,
so the video plays at half speed (2 s per wave period).
"""
import argparse, subprocess, tempfile
from pathlib import Path
import numpy as np
from scipy.special import jv, jvp, hankel1, h1vp
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import LightSource

OUT = Path(__file__).resolve().parent
G, D, H, T, A = 9.81, 1.0, 0.35, 1.0, 0.03
a, w = D / 2, 2 * np.pi / T
K = brentq(lambda k: G * k * np.tanh(k * H) - w * w, 1e-6, 100)
L = 2 * np.pi / K
M, R, NG = 40, 3.0, 181
Z_LIM, BOX_Z = 3 * A, 0.18
VEX = BOX_Z * 2 * R / (2 * Z_LIM)
NF, REPEAT, FPS = 60, 10, 30

ap = argparse.ArgumentParser()
ap.add_argument("--lang", choices=["en", "zh"], default="en")
ap.add_argument("--still", action="store_true")
args = ap.parse_args()
TXT = {
    "en": dict(title="Wave diffraction around a vertical circular cylinder (MacCamy–Fuchs theory)",
               sub=f"D = {D:g} m, h = {H:g} m, T = {T:g} s, A = {A:g} m (wavelength {L:.2f} m); "
                   f"left: free surface, vertical scale ×{VEX:.0f}",
               right="amplitude $|\\eta|/A$ (Fig. 7-4)", inc="incident wave", suffix=""),
    "zh": dict(title="垂直圓柱周圍的波浪繞射（MacCamy–Fuchs 理論）",
               sub=f"D = {D:g} m，h = {H:g} m，T = {T:g} s，A = {A:g} m（波長 {L:.2f} m）；"
                   f"左：水面，垂直放大 {VEX:.0f} 倍",
               right="振幅 $|\\eta|/A$（圖 7-4）", inc="入射波", suffix="_zh"),
}[args.lang]
plt.rcParams.update({"font.size": 18, "savefig.bbox": "standard", "mathtext.fontset": "dejavusans"})
if args.lang == "zh":
    _have = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = [f for f in ("Noto Sans CJK TC", "Microsoft JhengHei") if f in _have] + ["DejaVu Sans"]

g = np.linspace(-R, R, NG)
X, Y = np.meshgrid(g, g, indexing="ij")
r, th = np.hypot(X, Y), np.arctan2(Y, X)
inside = r < a
rr = np.where(inside, a, r)
eta_c = np.zeros_like(X, dtype=complex)
for m in range(M + 1):
    eps = 1 if m == 0 else 2
    eta_c += eps * 1j ** m * (jv(m, K * rr) - jvp(m, K * a) / h1vp(m, K * a) * hankel1(m, K * rr)) * np.cos(m * th)
eta_c *= A
eta_c[inside] = np.nan
amp = np.abs(eta_c) / A

fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
fig.text(0.02, 0.965, TXT["title"], fontsize=22, va="top")
fig.text(0.02, 0.895, TXT["sub"], fontsize=15, va="top", color="#444444")
ax3 = fig.add_axes([-0.03, -0.02, 0.64, 0.88], projection="3d", computed_zorder=False)
ax3.set_xlim(-R, R); ax3.set_ylim(-R, R); ax3.set_zlim(-Z_LIM, Z_LIM)
ax3.set_box_aspect((1, 1, BOX_Z)); ax3.view_init(elev=30, azim=-60)
ax3.set_axis_off()
tc = np.linspace(0, 2 * np.pi, 60)
zc = np.array([-Z_LIM, 1.8 * Z_LIM])
ax3.plot_surface(a * np.cos(tc)[:, None] + 0 * zc, a * np.sin(tc)[:, None] + 0 * zc,
                 np.tile(zc, (60, 1)), color="0.55", shade=True, linewidth=0, zorder=5)

ax2 = fig.add_axes([0.60, 0.10, 0.30, 0.62])
cf = ax2.contourf(X, Y, amp, levels=np.linspace(0, 2.0, 21), cmap="viridis", extend="max")
ax2.add_patch(plt.Circle((0, 0), a, color="0.55"))
ax2.set_aspect("equal"); ax2.set_xlim(-R, R); ax2.set_ylim(-R, R)
ax2.set_xlabel("x (m)"); ax2.set_ylabel("y (m)", labelpad=-4)
ax2.set_title(TXT["right"], fontsize=16, loc="left")
ax2.annotate("", xy=(-1.5, 2.2), xytext=(-2.85, 2.2), arrowprops=dict(arrowstyle="-|>", color="w", lw=2))
ax2.text(-2.85, 2.45, TXT["inc"], color="w", fontsize=14, va="bottom")
cb = fig.colorbar(cf, ax=ax2, fraction=0.05, pad=0.03, ticks=[0, 0.5, 1, 1.5, 2])
cb.outline.set_visible(False)
ls = LightSource(azdeg=300, altdeg=40)
cmap = plt.get_cmap("Blues_r")
ttxt = fig.text(0.02, 0.03, "", fontsize=18)
surf = None


def draw(ph):
    global surf
    eta = np.real(eta_c * np.exp(-1j * ph))
    filled = np.where(np.isnan(eta), 0.0, eta)
    rgb = ls.shade(filled, cmap=cmap, vert_exag=20, blend_mode="soft", vmin=-Z_LIM, vmax=Z_LIM)
    if surf is not None:
        surf.remove()
    surf = ax3.plot_surface(X, Y, eta, facecolors=rgb, rstride=1, cstride=1, linewidth=0,
                            antialiased=False, shade=False, zorder=1)
    ttxt.set_text(f"t / T = {ph / (2 * np.pi):.2f}")


if __name__ == "__main__":
    sfx = TXT["suffix"]
    draw(0.8)
    fig.savefig(OUT / f"cylinder_diffraction_maccamy_fuchs_frame{sfx}.png", dpi=150)
    if not args.still:
        with tempfile.TemporaryDirectory() as tmp:
            one = Path(tmp) / "one.mp4"
            writer = FFMpegWriter(fps=FPS, codec="libx264",
                                  extra_args=["-pix_fmt", "yuv420p", "-crf", "18", "-preset", "veryfast"])
            with writer.saving(fig, str(one), dpi=150):
                for ph in np.linspace(0, 2 * np.pi, NF, endpoint=False):
                    draw(ph)
                    writer.grab_frame()
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-stream_loop", str(REPEAT - 1), "-i", str(one),
                            "-c", "copy", str(OUT / f"cylinder_diffraction_maccamy_fuchs{sfx}.mp4")], check=True)
    plt.close(fig)
