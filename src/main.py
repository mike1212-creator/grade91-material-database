#!/usr/bin/env python3
"""
main.py — Grade 91 Material Property Database: Full Analysis Pipeline

Runs:
  1. Database initialization + summary
  2. Tensile property correlations + ASME comparison
  3. Larson-Miller creep rupture modeling + bootstrap CI
  4. Norton power law creep rate model
  5. Coffin-Manson fatigue modeling
  6. Creep-fatigue damage assessment
  7. NQA-1 data qualification audit
  8. Data gap analysis
  9. Publication-quality figures
  10. CSV export

Usage:
    python -m grade91_database.main
    # or
    python main.py
"""

import sys
import time
import json
import numpy as np
from pathlib import Path

# Handle both package and standalone execution
try:
    from .database import Grade91Database
    from .tensile import TensilePropertySet
    from .creep import LarsonMillerModel, NortonModel, MonkmanGrantModel
    from .fatigue import CoffinMansonModel, CreepFatigueDamage
    from .qualification import qualification_summary
    from .statistics import (bootstrap_ci, leave_one_out_cv,
                              detect_outliers, data_gap_analysis,
                              print_gap_analysis)
    from . import plotting
except ImportError:
    from database import Grade91Database
    from tensile import TensilePropertySet
    from creep import LarsonMillerModel, NortonModel, MonkmanGrantModel
    from fatigue import CoffinMansonModel, CreepFatigueDamage
    from qualification import qualification_summary
    from statistics import (bootstrap_ci, leave_one_out_cv,
                            detect_outliers, data_gap_analysis,
                            print_gap_analysis)
    import plotting


def main():
    t0 = time.time()

    print("\n" + "=" * 65)
    print("  Grade 91 (9Cr-1Mo-V-Nb) Material Property Database")
    print("  & Performance Modeling for Sodium-Cooled Fast Reactors")
    print("=" * 65)

    ROOT = Path(__file__).resolve().parent.parent
    OUT = ROOT / "output"
    OUT.mkdir(exist_ok=True)
    FIG = ROOT / "figures"
    FIG.mkdir(exist_ok=True)

    # ══════════════════════════════════════════════════════════════════════
    # 1. DATABASE
    # ══════════════════════════════════════════════════════════════════════
    print("\n[1/10] Initializing database ...")
    db = Grade91Database()
    db.summary()

    # ══════════════════════════════════════════════════════════════════════
    # 2. TENSILE PROPERTIES
    # ══════════════════════════════════════════════════════════════════════
    print("\n[2/10] Fitting tensile property correlations ...")
    tensile = TensilePropertySet()
    tensile.fit_all(db)
    tensile.summary()
    tensile.compare_to_code()

    # ══════════════════════════════════════════════════════════════════════
    # 3. LARSON-MILLER CREEP MODEL
    # ══════════════════════════════════════════════════════════════════════
    print("\n[3/10] Fitting Larson-Miller creep rupture model ...")
    T, sigma, t_r = db.get_creep_arrays()

    lm = LarsonMillerModel(C=30.0, poly_order=2)
    lm.fit(T, sigma, t_r)
    lm.summary()

    # Example predictions
    print("\n  Predicted rupture times:")
    for temp in [500, 550, 600]:
        for stress in [200, 150, 100]:
            tr = lm.predict_rupture_time(temp, stress)
            print(f"    T={temp}°C, σ={stress} MPa → t_r = {tr:,.0f} hr "
                  f"({tr/8760:.1f} years)")

    # ══════════════════════════════════════════════════════════════════════
    # 4. BOOTSTRAP CONFIDENCE INTERVALS
    # ══════════════════════════════════════════════════════════════════════
    print("\n[4/10] Bootstrap uncertainty quantification (1000 samples) ...")
    boot = bootstrap_ci(T, sigma, t_r, LarsonMillerModel, n_boot=1000)
    print(f"  R² = {boot['R2']['mean']:.4f} ± {boot['R2']['std']:.4f}")
    print(f"  R² 95% CI: [{boot['R2']['ci_lower']:.4f}, "
          f"{boot['R2']['ci_upper']:.4f}]")
    for i, ci_lo, ci_hi in zip(range(len(boot['coefficients']['mean'])),
                                boot['coefficients']['ci_lower'],
                                boot['coefficients']['ci_upper']):
        print(f"  Coeff a{i}: {boot['coefficients']['mean'][i]:.1f} "
              f"[{ci_lo:.1f}, {ci_hi:.1f}]")

    # ══════════════════════════════════════════════════════════════════════
    # 5. NORTON POWER LAW
    # ══════════════════════════════════════════════════════════════════════
    print("\n[5/10] Fitting Norton power law ...")
    recs = db.query_creep()
    mcr = np.array([r.min_creep_rate_per_hr for r in recs])
    T_n = np.array([r.test_temp_C for r in recs])
    sigma_n = np.array([r.stress_MPa for r in recs])

    norton = NortonModel()
    norton.fit(T_n, sigma_n, mcr)
    norton.summary()

    # ══════════════════════════════════════════════════════════════════════
    # 6. COFFIN-MANSON FATIGUE
    # ══════════════════════════════════════════════════════════════════════
    print("\n[6/10] Fitting Coffin-Manson fatigue models ...")
    fatigue_temps = [20, 400, 500, 550, 600]
    cm_models = []

    try:
        from .tensile import ASME_MODULUS
    except ImportError:
        from tensile import ASME_MODULUS
    for T_C in fatigue_temps:
        sr, Nf = db.get_fatigue_arrays(T_C, hold_time_min=0)
        if len(sr) < 3:
            print(f"  {T_C}°C: insufficient data ({len(sr)} points)")
            cm_models.append(None)
            continue

        # Get modulus at this temperature
        E = ASME_MODULUS.get(T_C, 175)
        cm = CoffinMansonModel(E_GPa=E)
        cm.fit(sr, Nf)
        cm_models.append(cm)
        print(f"  {T_C}°C: σ'_f={cm.sigma_f:.0f} MPa, b={cm.b:.4f}, "
              f"ε'_f={cm.eps_f:.4f}, c={cm.c:.4f}, R²={cm.R2:.3f}")

    # ══════════════════════════════════════════════════════════════════════
    # 7. CREEP-FATIGUE INTERACTION
    # ══════════════════════════════════════════════════════════════════════
    print("\n[7/10] Creep-fatigue damage assessment ...")
    cf = CreepFatigueDamage()

    # Example: 550°C, 0.6% strain range, different hold times
    T_cf = 550
    sr_cf = 0.6
    cm_550 = cm_models[fatigue_temps.index(550)]
    if cm_550 is not None:
        Nf_pure = cm_550.predict_life(sr_cf)

        print(f"\n  Creep-fatigue at {T_cf}°C, Δε = {sr_cf}%:")
        print(f"  {'Hold(min)':<12s} {'N_cf':<10s} {'Reduction':<12s} {'Status':<10s}")
        for ht in [0, 1, 10, 30, 60]:
            if ht == 0:
                n_cf = Nf_pure[0] if len(Nf_pure) > 0 else 1000
            else:
                n_cf = cf.hold_time_effect(Nf_pure[0], ht, T_cf)
            reduction = n_cf / Nf_pure[0] if Nf_pure[0] > 0 else 0
            status = "baseline" if ht == 0 else f"{(1-reduction)*100:.0f}% reduction"
            print(f"  {ht:<12d} {n_cf:<10.0f} {reduction:<12.2f} {status:<10s}")
    else:
        print(f"  Skipped: no fitted model for {T_cf}°C")

    # ══════════════════════════════════════════════════════════════════════
    # 8. NQA-1 QUALIFICATION
    # ══════════════════════════════════════════════════════════════════════
    print("\n[8/10] NQA-1 data qualification audit ...")
    qualification_summary(db)

    # ══════════════════════════════════════════════════════════════════════
    # 9. DATA GAP ANALYSIS
    # ══════════════════════════════════════════════════════════════════════
    print("\n[9/10] Data gap analysis ...")
    gaps = data_gap_analysis(T, sigma, t_r)
    print_gap_analysis(gaps)

    # Outlier detection
    outlier_mask, z_scores = detect_outliers(lm.residuals)
    n_outliers = np.sum(outlier_mask)
    print(f"\n  Outlier detection: {n_outliers}/{len(z_scores)} points "
          f"flagged (|z| > 3.0)")

    # LOOCV
    print("\n  Leave-one-out cross-validation:")
    loocv = leave_one_out_cv(T, sigma, t_r, LarsonMillerModel)
    print(f"    RMSE = {loocv['RMSE']:.1f} (LMP units)")
    print(f"    MAE  = {loocv['MAE']:.1f}")
    print(f"    Max error = {loocv['max_error']:.1f}")
    print(f"    Mean bias = {loocv['mean_bias']:.1f}")

    # ══════════════════════════════════════════════════════════════════════
    # 10. PLOTS + EXPORT
    # ══════════════════════════════════════════════════════════════════════
    print("\n[10/10] Generating plots and exporting data ...")

    plotting.plot_larson_miller(db, lm, out=FIG / "larson_miller_master_curve.png")
    plotting.plot_tensile_vs_temperature(db, tensile,
                                         out=FIG / "tensile_vs_temperature.png")
    plotting.plot_coffin_manson(db, cm_models, fatigue_temps,
                                out=FIG / "coffin_manson_fit.png")
    plotting.plot_creep_fatigue_damage(cf,
                                       out=FIG / "creep_fatigue_damage_diagram.png")
    plotting.plot_norton(db, norton, out=FIG / "norton_power_law.png")
    plotting.plot_data_gap_heatmap(gaps, out=FIG / "data_gap_heatmap.png")

    # Save CSVs
    db.save_csv(ROOT / "data")

    # Save model summary JSON
    summary = {
        "material": "Grade 91 (9Cr-1Mo-V-Nb)",
        "condition": "Normalized + Tempered",
        "database": {
            "tensile_records": len(db.tensile),
            "creep_records": len(db.creep),
            "fatigue_records": len([r for r in db.fatigue if r.hold_time_min == 0]),
            "creep_fatigue_records": len([r for r in db.fatigue if r.hold_time_min > 0]),
            "sources": len(db.sources),
        },
        "larson_miller": {
            "C": lm.C,
            "poly_order": lm.poly_order,
            "coefficients": lm.coeffs.tolist(),
            "R2": round(lm.R2, 4),
            "N_data": lm.n_data,
            "R2_bootstrap_95CI": [round(boot['R2']['ci_lower'], 4),
                                   round(boot['R2']['ci_upper'], 4)],
        },
        "norton": {
            "A": float(f"{norton.A:.3e}"),
            "n": round(norton.n, 2),
            "Q_kJ_mol": round(norton.Q, 0),
            "R2": round(norton.R2, 4),
        },
        "loocv": loocv,
        "outliers_detected": int(n_outliers),
    }

    with open(OUT / "model_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    elapsed = time.time() - t0
    print(f"\n  Outputs saved to {ROOT}/")
    print(f"  Total time: {elapsed:.1f} seconds")

    print("\n" + "=" * 65)
    print("  ANALYSIS COMPLETE")
    print("=" * 65)
    print(f"\n  Key results:")
    print(f"    Larson-Miller R² = {lm.R2:.4f} (95% CI: "
          f"[{boot['R2']['ci_lower']:.4f}, {boot['R2']['ci_upper']:.4f}])")
    print(f"    Norton n = {norton.n:.1f}, Q = {norton.Q:.0f} kJ/mol")
    print(f"    LOOCV RMSE = {loocv['RMSE']:.1f} LMP units")
    print(f"    Outliers: {n_outliers}/{len(z_scores)}")
    print(f"    Data gaps: "
          f"{sum(1 for g in gaps if 'NO_DATA' in g['status'])} regions "
          f"with no data")
    print(f"\n  Files:")
    print(f"    data/              — CSV databases with traceability")
    print(f"    figures/           — Publication plots")
    print(f"    output/model_summary.json — Model parameters + statistics")
    print("=" * 65)


if __name__ == "__main__":
    main()
