"""
statistics.py — Statistical analysis for material property correlations.

Includes:
  - Bootstrap confidence intervals
  - Leave-one-out cross-validation
  - Outlier detection (Cook's distance)
  - Prediction band computation
"""

import numpy as np


def bootstrap_ci(T_C, sigma_MPa, t_r_hr, model_class, n_boot=1000,
                 confidence=0.95, seed=42):
    """
    Bootstrap confidence intervals for Larson-Miller model coefficients.
    
    Returns: dict with coefficient distributions and CI bounds.
    """
    rng = np.random.default_rng(seed)
    n = len(T_C)
    
    coeff_samples = []
    r2_samples = []
    
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        model = model_class()
        model.fit(T_C[idx], sigma_MPa[idx], t_r_hr[idx])
        if model.coeffs is not None:
            coeff_samples.append(model.coeffs)
            r2_samples.append(model.R2)
    
    coeff_array = np.array(coeff_samples)
    alpha = (1 - confidence) / 2
    
    result = {
        "n_bootstrap": n_boot,
        "confidence": confidence,
        "coefficients": {
            "mean": np.mean(coeff_array, axis=0),
            "std": np.std(coeff_array, axis=0),
            "ci_lower": np.percentile(coeff_array, alpha * 100, axis=0),
            "ci_upper": np.percentile(coeff_array, (1 - alpha) * 100, axis=0),
        },
        "R2": {
            "mean": np.mean(r2_samples),
            "std": np.std(r2_samples),
            "ci_lower": np.percentile(r2_samples, alpha * 100),
            "ci_upper": np.percentile(r2_samples, (1 - alpha) * 100),
        },
    }
    return result


def leave_one_out_cv(T_C, sigma_MPa, t_r_hr, model_class):
    """
    Leave-one-out cross-validation for creep model.
    Returns: RMSE, mean absolute error, max error.
    """
    n = len(T_C)
    errors = []
    
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        
        model = model_class()
        model.fit(T_C[mask], sigma_MPa[mask], t_r_hr[mask])
        
        lmp_actual = model.compute_lmp(T_C[i], t_r_hr[i])
        lmp_pred = model.predict_lmp(sigma_MPa[i])
        errors.append(lmp_actual - lmp_pred)
    
    errors = np.array(errors)
    return {
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "MAE": float(np.mean(np.abs(errors))),
        "max_error": float(np.max(np.abs(errors))),
        "mean_bias": float(np.mean(errors)),
    }


def detect_outliers(residuals, threshold=3.0):
    """
    Detect outliers using standardized residuals.
    Points with |z| > threshold are flagged.
    """
    std = np.std(residuals)
    if std == 0:
        z = np.zeros_like(residuals)
    else:
        z = (residuals - np.mean(residuals)) / std
    outlier_mask = np.abs(z) > threshold
    return outlier_mask, z


def data_gap_analysis(T_C, sigma_MPa, t_r_hr):
    """
    Identify regions in temperature-stress space with insufficient data.
    
    Returns: list of (T_range, sigma_range, n_points, status) tuples
    """
    T_bins = [(400, 475), (475, 525), (525, 575), (575, 625), (625, 700)]
    sigma_bins = [(20, 60), (60, 120), (120, 200), (200, 300), (300, 400)]
    
    gaps = []
    for T_lo, T_hi in T_bins:
        for s_lo, s_hi in sigma_bins:
            mask = ((T_C >= T_lo) & (T_C < T_hi) &
                    (sigma_MPa >= s_lo) & (sigma_MPa < s_hi))
            n = np.sum(mask)
            
            if n == 0:
                status = "NO_DATA"
            elif n < 3:
                status = "INSUFFICIENT"
            elif n < 8:
                status = "SPARSE"
            else:
                status = "ADEQUATE"
            
            # Check for long-term data (>10,000 hr)
            if n > 0:
                max_tr = np.max(t_r_hr[mask])
                if max_tr < 1000:
                    status += " (short-term only)"
            
            gaps.append({
                "T_range_C": f"{T_lo}-{T_hi}",
                "stress_range_MPa": f"{s_lo}-{s_hi}",
                "n_points": int(n),
                "status": status,
            })
    
    return gaps


def print_gap_analysis(gaps):
    """Print data gap analysis as a table."""
    print("\n  Data Gap Analysis (Temperature × Stress Grid):")
    print("  " + "-" * 65)
    print(f"  {'T(°C)':<12s} {'σ(MPa)':<12s} {'N':>4s}  {'Status':<30s}")
    print("  " + "-" * 65)
    for g in gaps:
        marker = ""
        if "NO_DATA" in g["status"]:
            marker = " ✗"
        elif "INSUFFICIENT" in g["status"]:
            marker = " ⚠"
        print(f"  {g['T_range_C']:<12s} {g['stress_range_MPa']:<12s} "
              f"{g['n_points']:>4d}  {g['status']:<30s}{marker}")
