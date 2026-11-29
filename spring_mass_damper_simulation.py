"""Spring-mass-damper simulation (RK4) vs analytic solution; makes figures + results.json.
Requires: numpy, matplotlib   |   Run: python spring_mass_damper_simulation.py"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap

# figures + results.json are saved next to this script (or the current folder if run in a notebook)
OUT = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
plt.rcParams["font.family"] = ["Carlito", "DejaVu Sans"]  # falls back automatically
plt.rcParams["mathtext.fontset"] = "dejavusans"

INK = "#10303A"; TEAL = "#1F8A8A"; AMBER = "#F2A33A"; CORAL = "#E4572E"
GREY = "#8A9A9E"; TEXT = "#1B2A30"; MUTED = "#5B6B70"; LIGHT = "#F1F5F4"

# ---------------- simulation ----------------
m, k, x0, v0 = 1.0, 100.0, 0.10, 0.0
dt, T = 0.001, 4.0
w0 = np.sqrt(k / m)
cases = [
    dict(key="undamped", name="Undamped", b=0.0, color=GREY, ls="--"),
    dict(key="under", name="Underdamped", b=2.0, color=TEAL, ls="-"),
    dict(key="crit", name="Critically damped", b=20.0, color=AMBER, ls="-"),
    dict(key="over", name="Overdamped", b=40.0, color=CORAL, ls="-"),
]

def rk4(b):
    n = int(round(T / dt))
    t = np.linspace(0, T, n + 1)
    x = np.empty(n + 1); v = np.empty(n + 1)
    x[0], v[0] = x0, v0
    f = lambda x, v: (v, -(b * v + k * x) / m)
    for i in range(n):
        k1x, k1v = f(x[i], v[i])
        k2x, k2v = f(x[i] + 0.5 * dt * k1x, v[i] + 0.5 * dt * k1v)
        k3x, k3v = f(x[i] + 0.5 * dt * k2x, v[i] + 0.5 * dt * k2v)
        k4x, k4v = f(x[i] + dt * k3x, v[i] + dt * k3v)
        x[i + 1] = x[i] + dt / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
        v[i + 1] = v[i] + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
    return t, x, v

def analytic(t, b):
    z = b / (2 * np.sqrt(k * m))
    if z < 1 - 1e-12:
        wd = w0 * np.sqrt(1 - z**2)
        return x0 * np.exp(-z * w0 * t) * (np.cos(wd * t) + (z * w0 / wd) * np.sin(wd * t))
    if abs(z - 1) <= 1e-12:
        return x0 * (1 + w0 * t) * np.exp(-w0 * t)
    r = w0 * np.sqrt(z**2 - 1)
    s1, s2 = -z * w0 + r, -z * w0 - r
    return x0 * (s2 * np.exp(s1 * t) - s1 * np.exp(s2 * t)) / (s2 - s1)

def settle(t, x, frac=0.02):
    idx = np.where(np.abs(x) > frac * x0)[0]
    if len(idx) == 0: return 0.0
    if idx[-1] >= len(t) - 1: return None  # not settled in window
    return float(t[idx[-1] + 1])

def peaks(t, v, x):
    """times of maxima of x (v crosses + -> -), linear interpolation; returns times & amplitudes"""
    tp, xp = [], []
    for i in range(len(t) - 1):
        if v[i] > 0 and v[i + 1] <= 0:
            f = v[i] / (v[i] - v[i + 1])
            tp.append(t[i] + f * dt); xp.append(x[i] + f * (x[i + 1] - x[i]))
    return np.array(tp), np.array(xp)

res = {"params": dict(m=m, k=k, x0=x0, v0=v0, dt=dt, T=T, w0=w0), "cases": {}}
data = {}
for c in cases:
    t, x, v = rk4(c["b"])
    xa = analytic(t, c["b"])
    E = 0.5 * m * v**2 + 0.5 * k * x**2
    z = c["b"] / (2 * np.sqrt(k * m))
    damped = c["b"] > 0  # undamped never settles, so its settling time is null
    r = dict(b=c["b"], zeta=float(z), max_err=float(np.max(np.abs(x - xa))),
             E_end_frac=float(E[-1] / E[0]),
             E_drift=float(np.max(np.abs(E / E[0] - 1))),
             ts_sim=settle(t, x) if damped else None,
             ts_ana=settle(t, xa) if damped else None)
    if z < 1:
        wd = w0 * np.sqrt(1 - z**2)
        r["T_theory"] = float(2 * np.pi / wd)
        tp, xp = peaks(t, v, x)
        r["T_sim"] = float(np.mean(np.diff(tp)))
        if z > 0:
            r["logdec_theory"] = float(2 * np.pi * z / np.sqrt(1 - z**2))
            r["logdec_sim"] = float(np.mean(np.log(xp[:-1] / xp[1:])))
    res["cases"][c["key"]] = r
    data[c["key"]] = (t, x, v, xa, E)

with open(os.path.join(OUT, "results.json"), "w") as fh:
    json.dump(res, fh, indent=2)
print(json.dumps(res, indent=2))

def clean(ax, fs=8.5):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#B7C3C6")
    ax.tick_params(colors=MUTED, labelsize=fs, length=3)
    ax.grid(True, color="#E3EAEB", lw=0.6); ax.set_axisbelow(True)

def gradient_bg(fig, bottom, top):
    """Paint a vertical colour gradient behind everything in the figure."""
    gax = fig.add_axes([0, 0, 1, 1], zorder=-10)
    cmap = LinearSegmentedColormap.from_list("bg", [bottom, top])
    gax.imshow(np.linspace(0, 1, 256)[:, None], cmap=cmap, aspect="auto",
               extent=[0, 1, 0, 1], origin="lower")
    gax.set_axis_off()
    return gax

LIGHT_BOTTOM, LIGHT_TOP = "#DCEFEE", "#FFFFFF"   # light mint -> white

# ---------------- Fig A: x(t) four cases ----------------
fig, ax = plt.subplots(figsize=(3.565, 2.95), dpi=300)
for c in cases:
    t, x, *_ = data[c["key"]]
    ax.plot(t, x * 100, color=c["color"], ls=c["ls"], lw=1.8 if c["key"] != "undamped" else 1.2,
            label=f'b={c["b"]:g}')
tt = np.linspace(0, T, 800)
ax.plot(tt, 10 * np.exp(-1.0 * tt), color=TEAL, lw=0.7, ls=":")
ax.plot(tt, -10 * np.exp(-1.0 * tt), color=TEAL, lw=0.7, ls=":")
ax.set_xlim(0, 3); ax.set_ylim(-11, 16.5)
ax.set_xlabel("Time t (s)", fontsize=9, color=TEXT); ax.set_ylabel("Displacement x (cm)", fontsize=9, color=TEXT)
ax.set_title("Displacement vs time", fontsize=10.5, color=TEXT, fontweight="bold", loc="left")
ax.legend(fontsize=7.5, loc="upper center", ncol=4, frameon=False, columnspacing=0.8,
          handlelength=1.3, handletextpad=0.4, borderpad=0.2, bbox_to_anchor=(0.5, 1.0))
ax.text(2.98, 12.2, "b in N·s/m", fontsize=7, color=MUTED, ha="right")
clean(ax); fig.tight_layout(pad=0.6)
gradient_bg(fig, LIGHT_BOTTOM, LIGHT_TOP); ax.set_facecolor("none")
fig.savefig(f"{OUT}/fig_displacement.png", facecolor="white"); plt.close(fig)

# ---------------- Fig B: energy ----------------
fig, ax = plt.subplots(figsize=(3.565, 2.95), dpi=300)
for c in cases:
    t, x, v, xa, E = data[c["key"]]
    ax.plot(t, E / E[0], color=c["color"], ls=c["ls"], lw=1.8 if c["key"] != "undamped" else 1.2)
ax.plot(tt, np.exp(-2.0 * tt), color=TEAL, lw=0.8, ls=":")
ax.annotate("envelope e$^{-bt/m}$", xy=(1.0, np.exp(-2.0)), xytext=(1.25, 0.42), fontsize=8, color=TEAL,
            arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.7))
ax.set_xlim(0, 3); ax.set_ylim(-0.03, 1.05)
ax.set_xlabel("Time t (s)", fontsize=9, color=TEXT); ax.set_ylabel("Energy E / E$_0$", fontsize=9, color=TEXT)
ax.set_title("Energy dissipation", fontsize=10.5, color=TEXT, fontweight="bold", loc="left")
clean(ax); fig.tight_layout(pad=0.6)
gradient_bg(fig, LIGHT_BOTTOM, LIGHT_TOP); ax.set_facecolor("none")
fig.savefig(f"{OUT}/fig_energy.png", facecolor="white"); plt.close(fig)

# ---------------- Fig C: system schematic (slide 2) ----------------
def zigzag(ax, x1, x2, y, n, amp, **kw):
    xs = np.linspace(x1, x2, 2 * n + 1)
    ys = np.full_like(xs, y)
    ys[1::2] += np.tile([amp, -amp], n)[: len(ys[1::2])]
    ax.plot(xs, ys, **kw)

fig = plt.figure(figsize=(5.9, 2.45), dpi=300)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 10); ax.set_ylim(0, 4.15); ax.axis("off")
ax.set_facecolor("none")
gradient_bg(fig, LIGHT_BOTTOM, LIGHT_TOP)
ax.plot([0.8, 9.6], [0.5, 0.5], color=INK, lw=1.5)
for xh in np.arange(1.0, 9.6, 0.3): ax.plot([xh, xh - 0.18], [0.5, 0.32], color="#B7C3C6", lw=0.8)
ax.add_patch(Rectangle((0.4, 0.5), 0.4, 2.2, fc="#DDE6E7", ec=INK, lw=1.5, hatch="////"))
ax.add_patch(Rectangle((6.9, 0.5), 1.6, 1.7, fc="#FBE3BC", ec=INK, lw=1.6))
ax.text(7.7, 1.35, "m", ha="center", va="center", fontsize=15, color=INK, fontweight="bold", style="italic")
lw_ = 1.6
ax.plot([0.8, 1.7], [0.95, 0.95], color=INK, lw=lw_); zigzag(ax, 1.7, 5.9, 0.95, 9, 0.18, color=INK, lw=lw_)
ax.plot([5.9, 6.9], [0.95, 0.95], color=INK, lw=lw_)
ax.text(3.8, 1.3, "spring  (k)", ha="center", fontsize=9.5, color=TEAL, fontweight="bold")
yd = 1.9
ax.plot([0.8, 2.2], [yd, yd], color=INK, lw=lw_)
ax.plot([3.8, 2.2, 2.2, 3.8], [yd + 0.25, yd + 0.25, yd - 0.25, yd - 0.25], color=INK, lw=lw_)
ax.plot([3.0, 3.0], [yd - 0.2, yd + 0.2], color=INK, lw=2.4)
ax.plot([3.0, 6.9], [yd, yd], color=INK, lw=lw_)
ax.text(3.0, 2.38, "damper  (b)", ha="center", fontsize=9.5, color=CORAL, fontweight="bold")
ax.plot([6.0, 6.0], [0.5, 3.45], color=MUTED, lw=1.0, ls=(0, (4, 3)))
ax.text(6.0, 3.65, "x = 0 (equilibrium)", ha="center", fontsize=9, color=MUTED)
ax.add_patch(FancyArrowPatch((6.0, 3.2), (7.7, 3.2), arrowstyle="-|>", mutation_scale=11, color=INK, lw=1.4))
ax.text(7.95, 3.2, "x", fontsize=11, va="center", color=INK, style="italic")
ax.add_patch(FancyArrowPatch((7.7, 2.5), (6.45, 2.5), arrowstyle="-|>", mutation_scale=11, color=TEAL, lw=2))
ax.text(8.0, 2.5, r"$F_s = -kx$", fontsize=10.5, va="center", color=TEAL)
ax.add_patch(FancyArrowPatch((7.7, 2.85), (6.85, 2.85), arrowstyle="-|>", mutation_scale=11, color=CORAL, lw=2))
ax.text(8.0, 2.87, r"$F_d = -bv$", fontsize=10.5, va="center", color=CORAL)
fig.savefig(f"{OUT}/fig_schematic.png", facecolor="white"); plt.close(fig)

# ---------------- Fig D: simulator window (slide 4) ----------------
tshow = 0.45
t, x, v, xa, E = data["under"]; i = int(round(tshow / dt))
W, H = 4.8, 2.95
fig = plt.figure(figsize=(W, H), dpi=300, facecolor="#F4F7F6")
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(0, H); bg.axis("off")
bg.set_facecolor("none")
gradient_bg(fig, "#DDEBEC", "#F7FBFB")
bg.add_patch(Rectangle((0, H - 0.3), W, 0.3, fc=INK, ec="none"))
for j, cc in enumerate(["#E4572E", "#F2A33A", "#6FCF97"]): bg.add_patch(Circle((0.16 + 0.17 * j, H - 0.15), 0.045, fc=cc, ec="none"))
bg.text(W / 2, H - 0.15, "Spring–Mass–Damper Simulator", ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")
bg.add_patch(Rectangle((0.015, 0.015), W - 0.03, H - 0.33, fc="none", ec="#B7C3C6", lw=0.8))
# animation panel
bg.add_patch(Rectangle((0.12, 1.28), 2.95, 1.30, fc="white", ec="#D5DEE0", lw=0.8))
axa = fig.add_axes([0.12 / W, 1.28 / H, 2.95 / W, 1.30 / H]); axa.axis("off")
axa.set_xlim(-0.19, 0.19)
axa.set_ylim(0, 0.38 * 1.30 / 2.95)  # 1:1 scale: 0.38 m across 2.95 in
axa.add_patch(Rectangle((-0.185, 0.03), 0.012, 0.115, fc="#DDE6E7", ec=INK, lw=1, hatch="////"))
axa.plot([-0.185, 0.185], [0.03, 0.03], color=INK, lw=1)
xt = x[i]; bx = xt - 0.035
axa.add_patch(Rectangle((bx, 0.03), 0.07, 0.07, fc="#FBE3BC", ec=INK, lw=1.2))
axa.text(xt, 0.065, "m", ha="center", va="center", fontsize=9, color=INK, style="italic", fontweight="bold")
sp = np.linspace(-0.173, bx, 25); sy = np.full_like(sp, 0.052)
sy[3:-3:2] += 0.012; sy[4:-3:2] -= 0.012
axa.plot(np.r_[-0.173, sp[:3], sp[3:-3], sp[-3:]], np.r_[0.052, sy[:3], sy[3:-3], sy[-3:]], color=INK, lw=1)
axa.plot([-0.173, bx], [0.085, 0.085], color=CORAL, lw=0.9)
axa.plot([0, 0], [0.03, 0.14], color=MUTED, lw=0.8, ls=(0, (3, 2)))
axa.text(0.005, 0.134, "x = 0", fontsize=6.5, color=MUTED, ha="left", va="bottom")
axa.add_patch(FancyArrowPatch((0, 0.118), (xt, 0.118), arrowstyle="-|>", mutation_scale=7, color=TEAL, lw=1.1))
axa.text(-0.17, 0.12, f"x = {xt*100:+.2f} cm", fontsize=6.8, color=TEAL, ha="left", va="center", fontweight="bold")
# trace panel
bg.add_patch(Rectangle((0.12, 0.12), 2.95, 1.05, fc="white", ec="#D5DEE0", lw=0.8))
axt = fig.add_axes([0.42 / W, 0.31 / H, 2.55 / W, 0.80 / H])
axt.plot(t, x * 100, color=TEAL, lw=1.3); axt.axvline(tshow, color=AMBER, lw=1.2)
axt.plot([tshow], [xt * 100], "o", color=AMBER, ms=3.5)
axt.set_xlim(0, 3); axt.set_ylim(-11, 11)
axt.set_xlabel("t (s)", fontsize=6.5, color=MUTED, labelpad=1); axt.set_ylabel("x (cm)", fontsize=6.5, color=MUTED, labelpad=1)
clean(axt, 6.5)
# control panel
bg.add_patch(Rectangle((3.2, 0.12), 1.48, 2.46, fc="white", ec="#D5DEE0", lw=0.8))
bg.text(3.28, 2.44, "Parameters", fontsize=7.5, color=INK, fontweight="bold", va="center")
sl = [("m", "1.0 kg", 0.30), ("k", "100 N/m", 0.55), ("b", "2.0 N·s/m", 0.18), ("x₀", "10 cm", 0.50)]
for j, (nm, val, pos) in enumerate(sl):
    y = 2.12 - j * 0.31
    bg.text(3.28, y + 0.1, nm, fontsize=7, color=TEXT, va="center", style="italic")
    bg.text(4.62, y + 0.1, val, fontsize=6.8, color=MUTED, va="center", ha="right")
    bg.plot([3.30, 4.58], [y - 0.06, y - 0.06], color="#D5DEE0", lw=2.2, solid_capstyle="round")
    bg.plot([3.30, 3.30 + 1.28 * pos], [y - 0.06, y - 0.06], color=TEAL, lw=2.2, solid_capstyle="round")
    bg.add_patch(Circle((3.30 + 1.28 * pos, y - 0.06), 0.045, fc="white", ec=TEAL, lw=1.2))
bg.text(3.28, 0.99, "Readout", fontsize=7.5, color=INK, fontweight="bold", va="center")
ro = [f"ζ = {res['cases']['under']['zeta']:.2f}  (under)", f"t = {tshow:.2f} s",
      f"v = {v[i]:+.2f} m/s", f"E/E₀ = {E[i]/E[0]:.2f}"]
for j, s in enumerate(ro): bg.text(3.28, 0.82 - j * 0.14, s, fontsize=6.6, color=TEXT, va="center")
for j, (lab, fc_, tc) in enumerate([("Run", TEAL, "white"), ("Reset", "#E8EEEF", TEXT)]):
    bg.add_patch(Rectangle((3.28 + j * 0.72, 0.16), 0.64, 0.16, fc=fc_, ec="none"))
    bg.text(3.28 + j * 0.72 + 0.32, 0.24, lab, fontsize=6.6, color=tc, ha="center", va="center", fontweight="bold")
fig.savefig(f"{OUT}/fig_simulator.png", facecolor="#F4F7F6"); plt.close(fig)

# ---------------- Fig E: hero for title slide ----------------
fig = plt.figure(figsize=(6.0, 3.6), dpi=300, facecolor=INK)
gradient_bg(fig, INK, "#1C5A66")  # deep teal glow at the top
ax = fig.add_axes([0.03, 0.08, 0.94, 0.84]); ax.set_facecolor("none")
tt = np.linspace(0, 4, 2000); b = 2.0; z = b / (2 * np.sqrt(k * m))
xx = analytic(tt, b)
ax.plot(tt, 10 * np.exp(-z * w0 * tt), color="#7FD1C7", lw=1.0, ls=(0, (4, 3)))
ax.plot(tt, -10 * np.exp(-z * w0 * tt), color="#7FD1C7", lw=1.0, ls=(0, (4, 3)))
ax.plot(tt, xx * 100, color=AMBER, lw=2.8)
ax.axhline(0, color="#3E6470", lw=0.9)
ax.set_xlim(0, 4); ax.set_ylim(-13, 13); ax.axis("off")
ax.text(0.05, 11.8, "damped oscillation", color="#BFD6D8", fontsize=12, va="top")
ax.text(3.95, -11.6, "t", color="#BFD6D8", fontsize=12, ha="right", style="italic")
fig.savefig(f"{OUT}/fig_hero.png", facecolor=INK); plt.close(fig)
print("figures done")