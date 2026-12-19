#!/usr/bin/env python3
"""Generate every figure used by the docs and the report (PNG + PDF)."""
import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
from matplotlib.patches import Rectangle, FancyArrowPatch   # noqa: E402,F401

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIG = os.path.join(ROOT, "docs", "figures")
RES = os.path.join(ROOT, "sim", "results")
os.makedirs(FIG, exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#ec4647"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "lines.linewidth": 2, "savefig.dpi": 200, "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"))
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- 1. waveform
def waveform():
    from vcdvcd import VCDVCD
    path = os.path.join(ROOT, "sim", "tests", "N8", "t02_tiled_gemm_bias_relu", "wave.vcd")
    if not os.path.exists(path):
        print("skip waveform (run with +VCD first)")
        return
    sig = {
        "busy": "tb_tpu_top.dut.busy",
        "front-end state": "tb_tpu_top.dut.u_ctrl.fstate[1:0]",
        "shadow-weight state": "tb_tpu_top.dut.u_ctrl.sh_state[2:0]",
        "w_shift (WB→shadow)": "tb_tpu_top.dut.wb_re_d",
        "UB read (array in)": "tb_tpu_top.dut.arr_in_valid",
        "weight switch tag": "tb_tpu_top.dut.arr_in_sw",
        "array out valid": "tb_tpu_top.dut.arr_out_valid",
        "ACC write (RMW)": "tb_tpu_top.dut.s1_valid",
        "ACC read (ACT)": "tb_tpu_top.dut.act_re",
        "UB write (ACT out)": "tb_tpu_top.dut.act_out_valid",
    }
    v = VCDVCD(path, signals=list(sig.values()) + ["tb_tpu_top.clk"])
    clk = v["tb_tpu_top.clk"].tv
    edges = [t for t, x in clk if x == "1"]
    busy = v[sig["busy"]]
    t0 = next(t for t, x in busy.tv if x == "1")
    t1 = next(t for t, x in busy.tv if t > t0 and x == "0")
    edges = [e for e in edges if t0 - 30000 <= e <= t1 + 30000]
    enums = {"front-end state": ["IDLE", "WAIT", "ISSUE", "-"],
             "shadow-weight state": ["EMPTY", "LOAD", "FULL", "CLAIM", "WAVE", "", "", ""]}

    def series(name):
        s = v[sig[name]]
        return [int(s[e - 1], 2) if s[e - 1] not in ("x", "z") else 0 for e in edges]

    for zoom, (a, b), fname in [(True, (0, 110), "fig_waveform_zoom"), (False, (0, len(edges)), "fig_waveform_full")]:
        names = list(sig.keys())
        fig, ax = plt.subplots(figsize=(11, 0.42 * len(names) + 0.8))
        ax.grid(False)
        for k, nm in enumerate(names):
            y0 = (len(names) - 1 - k) * 1.0
            vals = series(nm)[a:b]
            x = np.arange(a, a + len(vals))
            if nm in enums:
                # bus style
                start = 0
                for i in range(1, len(vals) + 1):
                    if i == len(vals) or vals[i] != vals[start]:
                        ax.add_patch(Rectangle((x[start], y0 + .1), i - start, .6, fc="#eef4fc", ec=BLUE, lw=.7))
                        if zoom and i - start >= 3 or (not zoom and i - start >= 14):
                            ax.text(x[start] + (i - start) / 2, y0 + .4, enums[nm][vals[start]], ha="center",
                                    va="center", fontsize=6.5, color=INK)
                        start = i
            else:
                ax.step(np.append(x, x[-1] + 1), y0 + .1 + .6 * np.append(vals, vals[-1]), where="post",
                        color=ORANGE if "switch" in nm else BLUE, lw=1.2)
            ax.text(a - 1, y0 + .4, nm, ha="right", va="center", fontsize=8, color=INK)
        ax.set_xlim(a, b)
        ax.set_ylim(-.2, len(names))
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("clock cycle (from start of host 'start' write)")
        ax.set_title(("Zoom: first tiles of a 16 x 37 x 23 GEMM (N=8) - LOAD_W overlaps MATMUL"
                      if zoom else "Whole program: 15 weight tiles streamed back-to-back, then ACTIVATE"), loc="left")
        save(fig, fname)


# ---------------------------------------------------------------- 2. utilisation vs M
def util_vs_m():
    d = json.load(open(os.path.join(RES, "perf_util_vs_M.json")))
    ov = sorted([x for x in d if x["overlap"]], key=lambda x: x["M"])
    sq = sorted([x for x in d if not x["overlap"]], key=lambda x: x["M"])
    M = np.array([x["M"] for x in ov])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(M, [100 * x["util"] for x in ov], "-o", color=BLUE, ms=4, label="double-buffered weights (default)")
    ax[0].plot(M, [100 * x["util"] for x in sq], "-o", color=ORANGE, ms=4, label="SYNC after every tile (no overlap)")
    ax[0].axhline(80, color=INK2, lw=1, ls="--")
    ax[0].text(M[-1], 81.5, "bound KT/(KT+1) = 80 %\n(ACTIVATE is serialised)", ha="right", fontsize=7.5, color=INK2)
    ax[0].set_xscale("log", base=2)
    ax[0].set_xlabel("batch rows M")
    ax[0].set_ylabel("MAC utilisation (%)")
    ax[0].set_ylim(0, 100)
    ax[0].set_title("Array utilisation, GEMM M x 32 x 32 on 8x8", loc="left")
    ax[0].legend(loc="upper left", fontsize=7.5)
    sp = [s["cycles"] / o["cycles"] for o, s in zip(ov, sq)]
    ax[1].bar(range(len(M)), sp, color=BLUE, width=.7)
    ax[1].set_xticks(range(len(M)), M)
    ax[1].set_xlabel("batch rows M")
    ax[1].set_ylabel("speed-up from overlap (x)")
    ax[1].set_ylim(1, max(sp) * 1.15)
    ax[1].set_title("Speed-up of weight double-buffering", loc="left")
    for i, s in enumerate(sp):
        if i % 2 == 1 or i == len(sp) - 1:
            ax[1].text(i, s + .02, f"{s:.2f}", ha="center", fontsize=7, color=INK)
    save(fig, "fig_util_vs_M")


# ---------------------------------------------------------------- 3. scaling + area
def synth_table():
    rows = {}
    p = os.path.join(ROOT, "synth", "results.txt")
    for line in open(p):
        f = line.split()
        if len(f) >= 5:
            rows[(f[0], int(f[1]))] = dict(area=float(f[2]), cells=int(f[3]), delay=float(f[4]))
    return rows


def scaling():
    d = json.load(open(os.path.join(RES, "perf_scaling_N.json")))
    syn = synth_table()
    Ns = [x["N"] for x in d]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3))
    ax[0].bar([str(n) for n in Ns], [x["cycles"] for x in d], color=BLUE, width=.6)
    for i, x in enumerate(d):
        ax[0].text(i, x["cycles"] * 1.02, f"{x['cycles']}", ha="center", fontsize=7.5, color=INK)
    ax[0].set_title("Cycles, 64x64x64 GEMM", loc="left"); ax[0].set_xlabel("array size N")
    ax[1].bar([str(n) for n in Ns], [100 * x["util"] for x in d], color=BLUE, width=.6)
    for i, x in enumerate(d):
        ax[1].text(i, 100 * x["util"] + 1.5, f"{100 * x['util']:.0f} %", ha="center", fontsize=7.5, color=INK)
    ax[1].set_ylim(0, 100); ax[1].set_title("MAC utilisation", loc="left"); ax[1].set_xlabel("array size N")
    ar = [syn.get(("tpu_systolic_array", n), {}).get("area", np.nan) / 1e6 for n in Ns]
    ax[2].bar([str(n) for n in Ns], ar, color=BLUE, width=.6)
    for i, a in enumerate(ar):
        if not np.isnan(a):
            ax[2].text(i, a * 1.02, f"{a:.2f}", ha="center", fontsize=7.5, color=INK)
    ax[2].set_title("Array area, SKY130 HD (mm²)", loc="left"); ax[2].set_xlabel("array size N")
    save(fig, "fig_scaling_N")


def area_breakdown():
    syn = synth_table()
    top = syn.get(("tpu_top", 8))
    if not top:
        return
    arr = syn[("tpu_systolic_array", 8)]["area"]
    act = syn[("tpu_activation", 8)]["area"]
    ctl = syn[("tpu_controller", 8)]["area"]
    rest = max(top["area"] - arr - act - ctl, 0)
    parts = [("Systolic array (64 PEs + skew)", arr), ("Activation unit (8 lanes)", act),
             ("Controller + scoreboard", ctl), ("ACC RMW, muxing, CSRs", rest)]
    fig, ax = plt.subplots(figsize=(7.5, 2.4))
    ax.barh([p[0] for p in parts][::-1], [p[1] / 1e6 for p in parts][::-1], color=BLUE, height=.6)
    for i, (n, a) in enumerate(parts[::-1]):
        ax.text(a / 1e6 + .005, i, f"{a / 1e6:.3f} mm²  ({100 * a / top['area']:.0f} %)", va="center", fontsize=7.5, color=INK)
    ax.set_xlabel("standard-cell area (mm²), SRAM macros excluded")
    ax.set_xlim(0, max(p[1] for p in parts) / 1e6 * 1.45)
    ax.set_title(f"NanoTPU N=8 logic area: {top['area'] / 1e6:.3f} mm² (SKY130 HD, TT 1.8 V)", loc="left")
    save(fig, "fig_area_breakdown")


# ---------------------------------------------------------------- 4. dataflow illustration
def dataflow():
    n = 4
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, t in zip(axs, (2, 4, 7)):
        ax.grid(False); ax.set_aspect("equal"); ax.axis("off")
        for i in range(n):
            for j in range(n):
                r = t - i - j
                active = 0 <= r < 6
                ax.add_patch(Rectangle((j, n - 1 - i), .86, .86, fc=("#cce3fd" if active else "#f4f4f4"),
                                       ec=BLUE if active else AXIS, lw=1))
                ax.text(j + .43, n - 1 - i + .55, f"PE{i}{j}", ha="center", fontsize=6.5, color=INK2)
                if active:
                    ax.text(j + .43, n - 1 - i + .25, f"x{r}", ha="center", fontsize=9, color=INK, weight="bold")
        for i in range(n):
            ax.annotate("", xy=(-.05, n - 1 - i + .43), xytext=(-.55, n - 1 - i + .43),
                        arrowprops=dict(arrowstyle="->", color=INK2, lw=.8))
        for j in range(n):
            ax.annotate("", xy=(j + .43, -.6), xytext=(j + .43, -.05),
                        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=.8))
        ax.set_xlim(-1, n + .2); ax.set_ylim(-.8, n + .1)
        ax.set_title(f"cycle t = {t}", loc="center")
    fig.suptitle("Weight-stationary systolic wavefront (4x4): PE(i,j) works on input row x(t-i-j); "
                 "activations enter from the left (row i skewed by i), partial sums leave at the bottom",
                 x=.06, ha="left", fontsize=9, weight="bold", color=INK)
    save(fig, "fig_dataflow")


# ---------------------------------------------------------------- 5. digits demo
def digits():
    p = os.path.join(RES, "digits_demo.json")
    if not os.path.exists(p):
        return
    d = json.load(open(p))
    imgs = np.load(os.path.join(RES, "digits_test_images.npy"))
    fig, axs = plt.subplots(3, 8, figsize=(9, 3.6))
    for k, ax in enumerate(axs.flat):
        ax.imshow(imgs[k].reshape(8, 8), cmap="Greys", vmin=0, vmax=16)
        ok = d["sample_pred"][k] == d["sample_true"][k]
        ax.set_title(f"TPU: {d['sample_pred'][k]}", fontsize=8, color=INK if ok else RED)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.suptitle(f"8x8 digits classified by the RTL - test accuracy {100 * d['rtl_acc']:.1f} % "
                 f"(float {100 * d['float_acc']:.1f} %), {d['test_images']} images, {d['cycles']} cycles",
                 x=.02, ha="left", fontsize=10, weight="bold", color=INK)
    save(fig, "fig_digits_samples")

    cm = np.array(d["confusion"])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.grid(False)
    im = ax.imshow(cm, cmap="Blues")
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > cm.max() / 2 else INK)
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xlabel("predicted (RTL)"); ax.set_ylabel("true label")
    ax.set_title("Confusion matrix, INT8 on NanoTPU", loc="left")
    fig.colorbar(im, fraction=.046)
    save(fig, "fig_digits_confusion")


if __name__ == "__main__":
    for f in (waveform, util_vs_m, scaling, area_breakdown, dataflow, digits):
        try:
            f()
        except Exception as e:  # noqa: BLE001
            print("FAILED", f.__name__, e)
            if "--strict" in sys.argv:
                raise
