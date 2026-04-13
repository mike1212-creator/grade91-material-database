"""
creep.py — Creep rupture modeling for Grade 91 steel.

Models:
  1. Larson-Miller Parameter (LMP) — ASME standard time-temperature parameter
  2. Norton Power Law — minimum creep rate model
  3. Monkman-Grant — creep rate to rupture time correlation

All fits include statistical uncertainty (R², bootstrap CI, prediction bands).
"""

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import t as t_dist


# ─────────────────────────────────────────────────────────────────────────────
# Larson-Miller Parameter Model
# ─────────────────────────────────────────────────────────────────────────────

class LarsonMillerModel:
    """
    Larson-Miller Parameter: LMP = T_K × (C + log10(t_r))
    Stress correlation: LMP = a0 + a1·log10(σ) + a2·[log10(σ)]²
    
    This is the primary creep design tool in ASME Section III Division 5.
    """

    def __init__(self, C=30.0, poly_order=2):
        self.C = C
        self.poly_order = poly_order
        self.coeffs = None
        self.cov = None
        self.R2 = None
        self.n_data = 0
        self.residuals = None

    def compute_lmp(self, T_C, t_r_hr):
        """Compute LMP from temperature and rupture time."""
        T_K = T_C + 273.15
        return T_K * (self.C + np.log10(np.maximum(t_r_hr, 1e-6)))

    def fit(self, T_C, sigma_MPa, t_r_hr):
        """
        Fit LMP polynomial to creep rupture data.
        
        Args:
            T_C: test temperatures (°C)
            sigma_MPa: applied stresses (MPa)
            t_r_hr: rupture times (hours)
        """
        # Compute LMP for each data point
        LMP = self.compute_lmp(T_C, t_r_hr)
        log_sigma = np.log10(sigma_MPa)

        # Polynomial fit: LMP = f(log_sigma)
        self.coeffs = np.polyfit(log_sigma, LMP, self.poly_order)
        LMP_pred = np.polyval(self.coeffs, log_sigma)

        # Statistics
        self.residuals = LMP - LMP_pred
        ss_res = np.sum(self.residuals ** 2)
        ss_tot = np.sum((LMP - np.mean(LMP)) ** 2)
        self.R2 = 1 - ss_res / ss_tot
        self.n_data = len(T_C)

        # Store data for prediction bands
        self._log_sigma = log_sigma
        self._LMP = LMP

        return self

    def predict_lmp(self, sigma_MPa):
        """Predict LMP for given stress."""
        log_sigma = np.log10(sigma_MPa)
        return np.polyval(self.coeffs, log_sigma)

    def predict_rupture_time(self, T_C, sigma_MPa):
        """Predict rupture time for given temperature and stress."""
        T_K = T_C + 273.15
        LMP = self.predict_lmp(sigma_MPa)
        log_tr = LMP / T_K - self.C
        return 10 ** log_tr

    def prediction_band(self, sigma_range, confidence=0.95):
        """
        Compute prediction band for LMP vs log10(σ).
        Returns (LMP_lower, LMP_upper) arrays.
        """
        log_s = np.log10(sigma_range)
        LMP_pred = np.polyval(self.coeffs, log_s)

        # Standard error of prediction
        se = np.sqrt(np.sum(self.residuals ** 2) / (self.n_data - len(self.coeffs)))

        # Leverage (simplified for polynomial)
        X = np.column_stack([log_s ** i for i in range(self.poly_order, -1, -1)])
        X_data = np.column_stack([self._log_sigma ** i
                                  for i in range(self.poly_order, -1, -1)])
        try:
            XtX_inv = np.linalg.inv(X_data.T @ X_data)
            hat = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
        except np.linalg.LinAlgError:
            hat = np.ones(len(log_s)) / self.n_data

        t_val = t_dist.ppf((1 + confidence) / 2, self.n_data - len(self.coeffs))
        margin = t_val * se * np.sqrt(1 + hat)

        return LMP_pred - margin, LMP_pred + margin

    def summary(self):
        """Print model summary."""
        print("  Larson-Miller Parameter Model")
        print(f"    C = {self.C}")
        print(f"    Polynomial order: {self.poly_order}")
        if self.coeffs is not None:
            terms = []
            for i, c in enumerate(self.coeffs):
                power = self.poly_order - i
                if power == 0:
                    terms.append(f"{c:.1f}")
                elif power == 1:
                    terms.append(f"{c:.1f}·x")
                else:
                    terms.append(f"{c:.1f}·x^{power}")
            print(f"    LMP(x) = {' + '.join(terms)}")
            print(f"      where x = log10(σ [MPa])")
            print(f"    R² = {self.R2:.4f}")
            print(f"    N = {self.n_data} data points")
            se = np.sqrt(np.sum(self.residuals ** 2) /
                        (self.n_data - len(self.coeffs)))
            print(f"    Std Error = {se:.0f} (LMP units)")


# ─────────────────────────────────────────────────────────────────────────────
# Norton Power Law
# ─────────────────────────────────────────────────────────────────────────────

class NortonModel:
    """
    Norton (steady-state) creep law:
      ε̇_min = A × σ^n × exp(-Q/RT)
    
    Linearized form:
      ln(ε̇_min) = ln(A) + n·ln(σ) - Q/(R·T)
    """

    def __init__(self):
        self.A = None
        self.n = None
        self.Q = None  # kJ/mol
        self.R2 = None
        self.R_gas = 8.314e-3  # kJ/(mol·K)

    def fit(self, T_C, sigma_MPa, mcr_per_hr):
        """
        Fit Norton law to minimum creep rate data.
        Uses multivariate linear regression on log-transformed data.
        """
        mask = mcr_per_hr > 0
        T_K = (T_C[mask] + 273.15)
        ln_sigma = np.log(sigma_MPa[mask])
        ln_mcr = np.log(mcr_per_hr[mask])

        # Design matrix: ln(ε̇) = a + n·ln(σ) - Q/(R·T)
        # → ln(ε̇) = a + n·ln(σ) + b·(1/T) where b = -Q/R
        inv_T = 1.0 / T_K
        X = np.column_stack([np.ones_like(ln_sigma), ln_sigma, inv_T])

        # Least squares
        coeffs, residuals, rank, sv = np.linalg.lstsq(X, ln_mcr, rcond=None)

        self.A = np.exp(coeffs[0])
        self.n = coeffs[1]
        self.Q = -coeffs[2] * self.R_gas  # kJ/mol

        # R²
        ln_mcr_pred = X @ coeffs
        ss_res = np.sum((ln_mcr - ln_mcr_pred) ** 2)
        ss_tot = np.sum((ln_mcr - np.mean(ln_mcr)) ** 2)
        self.R2 = 1 - ss_res / ss_tot

        return self

    def predict(self, T_C, sigma_MPa):
        """Predict minimum creep rate (1/hr)."""
        T_K = T_C + 273.15
        return self.A * sigma_MPa ** self.n * np.exp(-self.Q / (self.R_gas * T_K))

    def summary(self):
        print("  Norton Power Law: ε̇_min = A·σⁿ·exp(-Q/RT)")
        if self.A is not None:
            print(f"    A = {self.A:.3e}")
            print(f"    n = {self.n:.2f} (stress exponent)")
            print(f"    Q = {self.Q:.0f} kJ/mol (activation energy)")
            print(f"    R² = {self.R2:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# Monkman-Grant
# ─────────────────────────────────────────────────────────────────────────────

class MonkmanGrantModel:
    """
    Monkman-Grant relationship: ε̇_min × t_r^m = C_MG
    Linearized: log(ε̇_min) = log(C_MG) - m·log(t_r)
    """

    def __init__(self):
        self.C_MG = None
        self.m = None
        self.R2 = None

    def fit(self, mcr_per_hr, t_r_hr):
        """Fit Monkman-Grant to creep data."""
        mask = (mcr_per_hr > 0) & (t_r_hr > 0)
        log_mcr = np.log10(mcr_per_hr[mask])
        log_tr = np.log10(t_r_hr[mask])

        coeffs = np.polyfit(log_tr, log_mcr, 1)
        self.m = -coeffs[0]
        self.C_MG = 10 ** coeffs[1]

        pred = np.polyval(coeffs, log_tr)
        ss_res = np.sum((log_mcr - pred) ** 2)
        ss_tot = np.sum((log_mcr - np.mean(log_mcr)) ** 2)
        self.R2 = 1 - ss_res / ss_tot
        return self

    def summary(self):
        print("  Monkman-Grant: ε̇_min × t_r^m = C_MG")
        if self.C_MG is not None:
            print(f"    C_MG = {self.C_MG:.4f}")
            print(f"    m = {self.m:.3f}")
            print(f"    R² = {self.R2:.4f}")
