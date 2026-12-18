"""Generate 300 DPI Arial publication figure for the 3-page Exporecerca Jove 2027 report."""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
FIG_PATH = os.path.join(PROJECT_ROOT, "report", "figures", "fig1_multimodal_results.png")


def build_figure():
    os.makedirs(os.path.dirname(FIG_PATH), exist_ok=True)
    plt.rcParams["font.family"] = "Arial"
    plt.rcParams["font.size"] = 8.5
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.8

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.35), dpi=300)
    fig.patch.set_facecolor("white")

    # -----------------------------------------------------------------
    # Panel A: Multi-Distance Detection & Calibration Gains
    # -----------------------------------------------------------------
    categories = [
        "1.5-2 m Face\nDetection (%)",
        "70 cm False\nAlerts (n=16)",
        "1.5-2 m False\nAlerts (n=13)",
        "Desktop A/B\nFalse Alerts",
    ]
    before_vals = [20.1, 93.8, 84.6, 100.0]
    after_vals = [99.3, 12.5, 0.0, 8.3]
    p_notes = ["+79.2 pp", "p<1e-5", "p<1e-4", "p<1e-6"]

    x = np.arange(len(categories))
    w = 0.34
    bars1 = ax1.bar(x - w / 2, before_vals, w, label="Baseline / Uncalibrated", color="#94A3B8", edgecolor="#475569", linewidth=0.5)
    bars2 = ax1.bar(x + w / 2, after_vals, w, label="Adaptive ROI / Calibrated", color="#1D4ED8", edgecolor="#1E3A8A", linewidth=0.5)

    for b in bars1:
        val = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2 - 0.02, val + 2.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=6.6, color="#334155")
    for idx, b in enumerate(bars2):
        val = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2 + 0.02, val + 2.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#1E3A8A")
        top_y = max(before_vals[idx], after_vals[idx]) + 11.5
        ax1.text(x[idx], top_y, p_notes[idx], ha="center", va="bottom", fontsize=6.5, color="#0F172A", style="italic")

    ax1.set_ylim(0, 128)
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontsize=7.0)
    ax1.set_ylabel("Percentage (%)", fontsize=8.0, fontweight="bold")
    ax1.set_title("A. Multi-Distance Detection & Calibration Impact", fontsize=8.6, fontweight="bold", pad=18, loc="left")
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        ncol=2,
        frameon=False,
        fontsize=6.7,
        handlelength=1.4,
        columnspacing=1.0,
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # -----------------------------------------------------------------
    # Panel B: Offline UWSTF Thermal Stress Index (Delta vs Neutral)
    # -----------------------------------------------------------------
    classes = [
        "Happy (n=130)",
        "Fear (n=82)",
        "Anger (n=61)",
        "Sad (n=92)",
        "Surprise (n=178)",
    ]
    deltas = [1.68, 3.53, 4.39, 6.93, 7.04]
    annots = ["+1.68 (ns)", "+3.53 (p=.024)", "+4.39 (p=.001)", "+6.93 (d=0.86, p<.001)", "+7.04 (p<.001)"]
    colors = ["#CBD5E1", "#F59E0B", "#EA580C", "#DC2626", "#7C3AED"]

    y = np.arange(len(classes))
    hbars = ax2.barh(y, deltas, height=0.56, color=colors, edgecolor="#334155", linewidth=0.5)
    for bar, ann in zip(hbars, annots):
        w_val = bar.get_width()
        ax2.text(w_val + 0.18, bar.get_y() + bar.get_height() / 2, ann, va="center", ha="left", fontsize=7.0, color="#0F172A", fontweight="bold" if "d=0.86" in ann else "normal")

    ax2.axvline(0, color="#475569", linewidth=0.9)
    ax2.set_xlim(0, 11.4)
    ax2.set_yticks(y)
    ax2.set_yticklabels(classes, fontsize=7.5)
    ax2.set_xlabel("Mean ΔTSI vs. Neutral Baseline (-3.44) [0-255 scale]", fontsize=7.6, fontweight="bold")
    ax2.set_title("B. Offline Thermal TSI Separation (UWSTF, n=640)", fontsize=8.8, fontweight="bold", pad=6, loc="left")
    ax2.grid(axis="x", linestyle="--", alpha=0.35, linewidth=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(pad=0.8, w_pad=1.6)
    fig.savefig(FIG_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {FIG_PATH}")


if __name__ == "__main__":
    build_figure()
