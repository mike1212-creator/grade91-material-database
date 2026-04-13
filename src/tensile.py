"""
tensile.py — Temperature-dependent tensile property correlations for Grade 91.

Fits polynomial correlations to:
  - Yield strength Sy(T)
  - Ultimate tensile strength Su(T)  
  - Young's modulus E(T)
  - Elongation at fracture

Includes comparison to ASME Section II Part D code minimum values.
"""

import numpy as np
from scipy.optimize import curve_fit


# ─────────────────────────────────────────────────────────────────────────────
# ASME Section II Part D Code Minimum Values (Grade 91)
# ─────────────────────────────────────────────────────────────────────────────

ASME_CODE_MINIMUMS = {
    # Temperature(°C): (Sy_min MPa, Su_min MPa)
    # From ASME Section II Part D, Table Y-1 and Table U
    20:  (415, 585),
    100: (395, 585),
    200: (370, 565),
    300: (345, 545),
    400: (315, 510),
    450: (295, 480),
    500: (270, 440),
    550: (240, 380),
    600: (195, 310),
    650: (150, 240),
}

# Young's modulus vs temperature (ASME Section II Part D, Table TM-1)
ASME_MODULUS = {
    # Temperature(°C): E (GPa)
    20:  211, 100: 206, 200: 199, 300: 192, 400: 184,
    500: 175, 550: 169, 600: 160, 650: 148,
}


class TensileCorrelation:
    """
    Temperature-dependent tensile property correlations.
    Fits polynomial regression to experimental data.
    """

    def __init__(self, property_name, units="MPa"):
        self.property_name = property_name
        self.units = units
        self.coeffs = None
        self.poly_order = None
        self.R2 = None
        self.n_data = 0
        self.T_range = (0, 700)

    def fit(self, T_C, values, poly_order=3):
        """Fit polynomial correlation: property = f(T)."""
        self.poly_order = poly_order
        self.coeffs = np.polyfit(T_C, values, poly_order)
        pred = np.polyval(self.coeffs, T_C)
        ss_res = np.sum((values - pred) ** 2)
        ss_tot = np.sum((values - np.mean(values)) ** 2)
        self.R2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        self.n_data = len(T_C)
        self.T_range = (float(np.min(T_C)), float(np.max(T_C)))
        self._residuals = values - pred
        self._T_data = np.array(T_C, dtype=float)
        return self

    def predict(self, T_C):
        """Predict property at given temperature(s)."""
        return np.polyval(self.coeffs, T_C)

    def confidence_band(self, T_array, confidence=0.95):
        """Compute confidence interval for the mean prediction."""
        from scipy.stats import t as t_dist
        T_array = np.atleast_1d(np.asarray(T_array, dtype=float))
        pred = self.predict(T_array)

        dof = max(self.n_data - self.poly_order - 1, 1)
        mse = np.sum(self._residuals ** 2) / dof

        # Design matrices (Vandermonde) for data and prediction points
        X_data = np.column_stack([self._T_data ** p
                                  for p in range(self.poly_order, -1, -1)])
        X_pred = np.column_stack([T_array ** p
                                  for p in range(self.poly_order, -1, -1)])

        # Leverage for each prediction point: h_ii = x_i' (X'X)^-1 x_i
        XtX_inv = np.linalg.inv(X_data.T @ X_data)
        h = np.einsum("ij,jk,ik->i", X_pred, XtX_inv, X_pred)

        t_val = t_dist.ppf((1 + confidence) / 2, dof)
        margin = t_val * np.sqrt(mse * h)
        return pred - margin, pred + margin

    def summary(self):
        print(f"  {self.property_name} ({self.units}) vs Temperature")
        if self.coeffs is not None:
            print(f"    Polynomial order: {self.poly_order}")
            print(f"    R² = {self.R2:.4f}")
            print(f"    N = {self.n_data} data points")
            print(f"    Range: {self.T_range[0]:.0f}–{self.T_range[1]:.0f}°C")


class TensilePropertySet:
    """Manages all tensile property correlations together."""

    def __init__(self):
        self.Sy = TensileCorrelation("Yield Strength", "MPa")
        self.Su = TensileCorrelation("Ultimate Tensile Strength", "MPa")
        self.elongation = TensileCorrelation("Elongation", "%")
        self.E = None  # Modulus fit

    def fit_all(self, db):
        """Fit all correlations from database."""
        # Yield strength
        T, Sy = db.get_tensile_arrays("yield_strength_MPa")
        self.Sy.fit(T, Sy, poly_order=3)

        # UTS
        T, Su = db.get_tensile_arrays("ultimate_strength_MPa")
        self.Su.fit(T, Su, poly_order=3)

        # Elongation
        T, el = db.get_tensile_arrays("elongation_pct")
        self.elongation.fit(T, el, poly_order=2)

        # Young's modulus from ASME code values
        T_E = np.array(list(ASME_MODULUS.keys()), dtype=float)
        E_vals = np.array(list(ASME_MODULUS.values()), dtype=float)
        self.E = TensileCorrelation("Young's Modulus", "GPa")
        self.E.fit(T_E, E_vals, poly_order=2)

        return self

    def summary(self):
        print("\n  Tensile Property Correlations:")
        print("  " + "-" * 50)
        self.Sy.summary()
        self.Su.summary()
        self.elongation.summary()
        self.E.summary()

    def compare_to_code(self):
        """Compare fitted correlations to ASME code minimums."""
        print("\n  Comparison to ASME Section II Part D Code Minimums:")
        print(f"  {'T(°C)':>6s} {'Sy_fit':>8s} {'Sy_code':>8s} {'Ratio':>7s}"
              f"  {'Su_fit':>8s} {'Su_code':>8s} {'Ratio':>7s}")
        print("  " + "-" * 60)
        for T in sorted(ASME_CODE_MINIMUMS.keys()):
            sy_code, su_code = ASME_CODE_MINIMUMS[T]
            sy_fit = self.Sy.predict(T)
            su_fit = self.Su.predict(T)
            print(f"  {T:>6.0f} {sy_fit:>8.1f} {sy_code:>8d} {sy_fit/sy_code:>7.2f}"
                  f"  {su_fit:>8.1f} {su_code:>8d} {su_fit/su_code:>7.2f}")
