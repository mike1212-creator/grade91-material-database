"""
plotting.py — Publication-quality plots for Grade 91 property database.

Generates:
  1. Larson-Miller master curve with prediction bands
  2. Tensile properties vs temperature with ASME code minimums
  3. Coffin-Manson fatigue curve
  4. Creep-fatigue damage diagram (D-diagram)
  5. Norton power law (creep rate vs stress)
  6. Data qualification summary
"""

import numpy as np
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


FIGDIR = Path(__file__).resolve().parent.parent / "figures"
DPI = 200
COLORS = {
    450: "#1f77b4", 500: "#ff7f0e", 525: "#2ca02c", 550: "#d62728",
    575: "#9467bd", 600: "#8c564b", 625: "#e377c2", 650: "#7f7f7f",
    20: "#17becf", 100: "#bcbd22", 200: "#ff9896", 300: "#c5b0d5",
    400: "#c49c94",
}


def setup():
    FIGDIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "legend.fontsize": 9,
    })


def plot_larson_miller(db, lm_model, out=None):
    """Larson-Miller master curve with prediction bands."""
    setup()
    fig, ax = plt.subplots(figsize=(10, 7))

    T, sigma, t_r = db.get_creep_arrays()
    LMP = lm_model.compute_lmp(T, t_r)
    temps = sorted(set(T))

    for temp in temps:
        mask = T == temp
        c = COLORS.get(int(temp), "#333333")
        ax.scatter(np.log10(sigma[mask]), LMP[mask], c=c, s=25, alpha=0.7,
                   edgecolors="black", linewidths=0.3, zorder=3,
                   label=f"{int(temp)}°C")

    # Fit line + prediction band
    s_range = np.linspace(15, 450, 200)
    LMP_fit = lm_model.predict_lmp(s_range)
    LMP_lo, LMP_hi = lm_model.prediction_band(s_range, confidence=0.95)

    ax.plot(np.log10(s_range), LMP_fit, "k-", lw=2, zorder=4,
            label=f"Polynomial fit (R²={lm_model.R2:.4f})")
    ax.fill_between(np.log10(s_range), LMP_lo, LMP_hi,
                    alpha=0.15, color="gray", label="95% prediction band")

    ax.set_xlabel("log₁₀(Stress [MPa])")
    ax.set_ylabel(f"Larson-Miller Parameter (C={lm_model.C})")
    ax.set_title("Grade 91 (9Cr-1Mo-V-Nb) — Larson-Miller Master Curve")
    ax.legend(ncol=2, loc="upper right", framealpha=0.9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = out or FIGDIR / "larson_miller_master_curve.png"
    fig.savefig(str(path), dpi=DPI)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_tensile_vs_temperature(db, tensile_set, out=None):
    """Tensile properties vs temperature with ASME code minimums."""
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Yield strength
    ax = axes[0]
    T, Sy = db.get_tensile_arrays("yield_strength_MPa")
    ax.scatter(T, Sy, c="#2196F3", s=20, alpha=0.6, edgecolors="black",
               linewidths=0.3, label="Test data", zorder=3)

    T_fit = np.linspace(0, 680, 200)
    ax.plot(T_fit, tensile_set.Sy.predict(T_fit), "b-", lw=2,
            label=f"Correlation (R²={tensile_set.Sy.R2:.4f})", zorder=4)

    try:
        from .tensile import ASME_CODE_MINIMUMS
    except ImportError:
        from tensile import ASME_CODE_MINIMUMS
    T_code = sorted(ASME_CODE_MINIMUMS.keys())
    Sy_code = [ASME_CODE_MINIMUMS[t][0] for t in T_code]
    ax.plot(T_code, Sy_code, "r--", lw=2, marker="s", ms=5,
            label="ASME Sec II min", zorder=5)

    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Yield Strength (MPa)")
    ax.set_title("Yield Strength vs Temperature")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-20, 700)
    ax.set_ylim(0, 650)

    # UTS
    ax = axes[1]
    T, Su = db.get_tensile_arrays("ultimate_strength_MPa")
    ax.scatter(T, Su, c="#FF5722", s=20, alpha=0.6, edgecolors="black",
               linewidths=0.3, label="Test data", zorder=3)
    ax.plot(T_fit, tensile_set.Su.predict(T_fit), "r-", lw=2,
            label=f"Correlation (R²={tensile_set.Su.R2:.4f})", zorder=4)

    Su_code = [ASME_CODE_MINIMUMS[t][1] for t in T_code]
    ax.plot(T_code, Su_code, "k--", lw=2, marker="s", ms=5,
            label="ASME Sec II min", zorder=5)

    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Ultimate Tensile Strength (MPa)")
    ax.set_title("UTS vs Temperature")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-20, 700)
    ax.set_ylim(0, 800)

    fig.suptitle("Grade 91 — Tensile Properties vs Temperature", fontsize=14,
                 fontweight="bold", y=1.02)
    fig.tight_layout()
    path = out or FIGDIR / "tensile_vs_temperature.png"
    fig.savefig(str(path), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_coffin_manson(db, cm_models, temps, out=None):
    """Coffin-Manson strain-life curves at multiple temperatures."""
    setup()
    fig, ax = plt.subplots(figsize=(9, 6))

    Nf_range = np.logspace(1, 7, 200)

    for T_C, model in zip(temps, cm_models):
        sr, Nf = db.get_fatigue_arrays(T_C, hold_time_min=0)
        c = COLORS.get(int(T_C), "#333333")
        if len(sr) > 0:
            ax.scatter(Nf, sr, c=c, s=30, alpha=0.7, edgecolors="black",
                       linewidths=0.3, zorder=3)

        if model is None or model.sigma_f is None:
            continue
        eps_a = model.predict_strain_amplitude(Nf_range) * 200  # to %
        ax.plot(Nf_range, eps_a, "-", color=c, lw=2,
                label=f"{int(T_C)}°C", zorder=4)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Cycles to Failure (N_f)")
    ax.set_ylabel("Total Strain Range (%)")
    ax.set_title("Grade 91 — Coffin-Manson Fatigue Life Curves")
    ax.legend()
    ax.grid(True, alpha=0.3, which="both")
    ax.set_xlim(10, 1e7)
    ax.set_ylim(0.1, 5)
    fig.tight_layout()
    path = out or FIGDIR / "coffin_manson_fit.png"
    fig.savefig(str(path), dpi=DPI)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_creep_fatigue_damage(cf_model, out=None):
    """ASME creep-fatigue damage diagram."""
    setup()
    fig, ax = plt.subplots(figsize=(7, 7))

    # ASME envelope
    Df_env, Dc_env = cf_model.generate_envelope_curve()
    ax.plot(Df_env, Dc_env, "r-", lw=2.5, label="ASME Sec III Div 5 envelope")
    ax.fill_between(Df_env, Dc_env, 0, alpha=0.08, color="green",
                    label="Acceptable region")

    # Unit damage lines
    ax.plot([0, 1], [1, 0], "k--", lw=1, alpha=0.3, label="Linear damage (D=1)")

    # Example data points (simulated)
    rng = np.random.default_rng(789)
    n_pts = 20
    Df_pts = rng.uniform(0.02, 0.8, n_pts)
    Dc_pts = rng.uniform(0.001, 0.3, n_pts)
    inside = [cf_model.is_within_envelope(df, dc) for df, dc in zip(Df_pts, Dc_pts)]

    ax.scatter(Df_pts[np.array(inside)], Dc_pts[np.array(inside)],
               c="green", s=50, marker="o", edgecolors="black", linewidths=0.5,
               zorder=5, label="Pass")
    ax.scatter(Df_pts[~np.array(inside)], Dc_pts[~np.array(inside)],
               c="red", s=50, marker="x", linewidths=2,
               zorder=5, label="Fail")

    ax.set_xlabel("Fatigue Damage Fraction (D_f)")
    ax.set_ylabel("Creep Damage Fraction (D_c)")
    ax.set_title("Grade 91 — Creep-Fatigue Interaction Diagram\n"
                 "(ASME Section III Division 5)")
    ax.set_xlim(0, 1.1)
    ax.set_ylim(0, 1.1)
    ax.set_aspect("equal")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = out or FIGDIR / "creep_fatigue_damage_diagram.png"
    fig.savefig(str(path), dpi=DPI)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_norton(db, norton_model, out=None):
    """Norton power law: creep rate vs stress at multiple temperatures."""
    setup()
    fig, ax = plt.subplots(figsize=(9, 6))

    T, sigma, t_r = db.get_creep_arrays()
    recs = db.query_creep()
    mcr = np.array([r.min_creep_rate_per_hr for r in recs])

    temps = sorted(set(T))
    for temp in temps:
        mask = (T == temp) & (mcr > 0)
        if np.sum(mask) < 2:
            continue
        c = COLORS.get(int(temp), "#333333")
        ax.scatter(sigma[mask], mcr[mask], c=c, s=25, alpha=0.7,
                   edgecolors="black", linewidths=0.3, zorder=3,
                   label=f"{int(temp)}°C")

    # Norton prediction lines
    s_range = np.logspace(1.2, 2.7, 100)
    for temp in [500, 550, 600, 650]:
        c = COLORS.get(temp, "#333333")
        mcr_pred = norton_model.predict(temp, s_range)
        ax.plot(s_range, mcr_pred, "-", color=c, lw=1.5, alpha=0.8, zorder=4)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Stress (MPa)")
    ax.set_ylabel("Minimum Creep Rate (1/hr)")
    ax.set_title(f"Grade 91 — Norton Power Law "
                 f"(n={norton_model.n:.1f}, Q={norton_model.Q:.0f} kJ/mol)")
    ax.legend(ncol=2, fontsize=8)
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    path = out or FIGDIR / "norton_power_law.png"
    fig.savefig(str(path), dpi=DPI)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_data_gap_heatmap(gaps, out=None):
    """Heatmap of data coverage across temperature-stress grid."""
    setup()
    fig, ax = plt.subplots(figsize=(9, 6))

    T_labels = sorted(set(g["T_range_C"] for g in gaps))
    s_labels = sorted(set(g["stress_range_MPa"] for g in gaps))

    matrix = np.zeros((len(s_labels), len(T_labels)))
    for g in gaps:
        i = s_labels.index(g["stress_range_MPa"])
        j = T_labels.index(g["T_range_C"])
        matrix[i, j] = g["n_points"]

    im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto", origin="lower",
                   vmin=0, vmax=20)

    ax.set_xticks(range(len(T_labels)))
    ax.set_xticklabels(T_labels, fontsize=9)
    ax.set_yticks(range(len(s_labels)))
    ax.set_yticklabels(s_labels, fontsize=9)
    ax.set_xlabel("Temperature Range (°C)")
    ax.set_ylabel("Stress Range (MPa)")
    ax.set_title("Grade 91 — Creep Data Coverage Map\n"
                 "(Green = adequate data, Red = gap)")

    for i in range(len(s_labels)):
        for j in range(len(T_labels)):
            val = int(matrix[i, j])
            color = "white" if val < 5 else "black"
            ax.text(j, i, str(val), ha="center", va="center",
                    fontsize=10, fontweight="bold", color=color)

    fig.colorbar(im, ax=ax, label="Number of Data Points", shrink=0.8)
    fig.tight_layout()
    path = out or FIGDIR / "data_gap_heatmap.png"
    fig.savefig(str(path), dpi=DPI)
    plt.close(fig)
    print(f"  Saved: {path}")
