"""
fatigue.py — Fatigue and creep-fatigue modeling for Grade 91 steel.

Models:
  1. Coffin-Manson — strain-life relationship
  2. Creep-fatigue interaction — damage summation (ASME D-diagram)
  3. Hold-time effect — life reduction factor
"""

import numpy as np
from scipy.optimize import curve_fit, brentq


class CoffinMansonModel:
    """
    Coffin-Manson strain-life relationship:
      Δε_t/2 = (σ'_f/E)·(2N_f)^b + ε'_f·(2N_f)^c
    
    where:
      σ'_f = fatigue strength coefficient
      b    = fatigue strength exponent
      ε'_f = fatigue ductility coefficient
      c    = fatigue ductility exponent
      E    = Young's modulus at test temperature
    """

    def __init__(self, E_GPa=175):
        self.E_GPa = E_GPa
        self.sigma_f = None
        self.b = None
        self.eps_f = None
        self.c = None
        self.R2 = None

    def _strain_amplitude(self, Nf, sigma_f, b, eps_f, c):
        """Compute total strain amplitude from Coffin-Manson."""
        E_MPa = self.E_GPa * 1000
        elastic = (sigma_f / E_MPa) * (2 * Nf) ** b
        plastic = eps_f * (2 * Nf) ** c
        return elastic + plastic

    def fit(self, strain_range_pct, cycles_to_failure):
        """
        Fit Coffin-Manson to strain-controlled fatigue data.
        strain_range_pct: total strain range in %
        cycles_to_failure: cycles to failure
        """
        eps_a = strain_range_pct / 200  # convert to half-range fraction

        # Initial guesses typical for Grade 91
        p0 = [800, -0.10, 0.4, -0.60]

        try:
            popt, pcov = curve_fit(
                self._strain_amplitude,
                cycles_to_failure.astype(float), eps_a,
                p0=p0,
                bounds=([100, -0.3, 0.01, -1.0],
                        [2000, -0.01, 5.0, -0.2]),
                maxfev=10000,
            )
            self.sigma_f, self.b, self.eps_f, self.c = popt

            # R²
            pred = self._strain_amplitude(cycles_to_failure, *popt)
            ss_res = np.sum((eps_a - pred) ** 2)
            ss_tot = np.sum((eps_a - np.mean(eps_a)) ** 2)
            self.R2 = 1 - ss_res / ss_tot

        except Exception as e:
            print(f"  Warning: Coffin-Manson fit failed: {e}")
            # Use default Grade 91 values
            self.sigma_f, self.b, self.eps_f, self.c = 800, -0.10, 0.45, -0.60
            self.R2 = 0.0

        return self

    def predict_life(self, strain_range_pct):
        """Predict fatigue life for given strain range."""
        eps_a = strain_range_pct / 200

        lives = []
        for ea in np.atleast_1d(eps_a):
            def res(log_Nf, target=ea):
                Nf = 10 ** log_Nf
                return self._strain_amplitude(
                    Nf, self.sigma_f, self.b, self.eps_f, self.c) - target

            try:
                log_Nf = brentq(res, 0, 8)
                lives.append(10 ** log_Nf)
            except Exception:
                lives.append(np.nan)

        return np.array(lives)

    def predict_strain_amplitude(self, Nf_array):
        """Predict total strain amplitude for given lives."""
        return self._strain_amplitude(
            Nf_array, self.sigma_f, self.b, self.eps_f, self.c)

    def transition_life(self):
        """Compute transition life where elastic = plastic strain."""
        E_MPa = self.E_GPa * 1000
        # At transition: (σ'_f/E)(2Nt)^b = ε'_f(2Nt)^c
        # 2Nt = (ε'_f·E/σ'_f)^(1/(b-c))
        two_Nt = (self.eps_f * E_MPa / self.sigma_f) ** (1 / (self.b - self.c))
        return two_Nt / 2

    def summary(self):
        print("  Coffin-Manson Model:")
        if self.sigma_f is not None:
            print(f"    σ'_f = {self.sigma_f:.0f} MPa")
            print(f"    b    = {self.b:.4f}")
            print(f"    ε'_f = {self.eps_f:.4f}")
            print(f"    c    = {self.c:.4f}")
            print(f"    E    = {self.E_GPa:.0f} GPa")
            print(f"    R²   = {self.R2:.4f}")
            Nt = self.transition_life()
            print(f"    Transition life N_t = {Nt:.0f} cycles")


class CreepFatigueDamage:
    """
    Creep-fatigue interaction diagram (D-diagram) per ASME Section III Div 5.
    
    Total damage: D_f + D_c ≤ D_limit
    
    D_f = Σ(n/N_d) — fatigue damage (actual cycles / design allowable)
    D_c = Σ(Δt/t_d) — creep damage (hold time / creep rupture time)
    
    ASME bilinear envelope for Grade 91:
      intersects at (D_f, D_c) = (0.1, 0.01) — conservative
    """

    def __init__(self):
        # ASME Sec III Div 5 creep-fatigue envelope for Grade 91
        # Bilinear: passes through (1,0), (0.1, 0.01), (0, 1)
        self.envelope_points = np.array([
            [0.0, 1.0],
            [0.1, 0.01],
            [1.0, 0.0],
        ])

    def compute_fatigue_damage(self, n_cycles, Nd_allowable):
        """D_f = n / N_d"""
        return n_cycles / max(Nd_allowable, 1)

    def compute_creep_damage(self, hold_time_hr, t_rupture_hr):
        """D_c = Δt / t_d (per cycle, multiply by n_cycles for total)."""
        return hold_time_hr / max(t_rupture_hr, 1)

    def is_within_envelope(self, Df, Dc):
        """Check if (Df, Dc) point is inside the ASME envelope."""
        # Below the bilinear line?
        # Line 1: (1,0) to (0.1, 0.01)
        # Line 2: (0.1, 0.01) to (0, 1)
        if Df >= 0.1:
            # Segment 1: Dc_limit = 0.01 * (1 - Df) / (1 - 0.1)
            Dc_limit = 0.01 * (1 - Df) / 0.9
        else:
            # Segment 2: Dc_limit = 0.01 + (1 - 0.01) * (0.1 - Df) / 0.1
            Dc_limit = 0.01 + 0.99 * (0.1 - Df) / 0.1
        return Dc <= Dc_limit

    def hold_time_effect(self, pure_fatigue_life, hold_time_min, T_C=550):
        """
        Estimate creep-fatigue life from pure fatigue life and hold time.
        Empirical reduction based on Grade 91 literature.
        
        N_cf = N_f × (1 + t_h/t_0)^(-α)
        where t_0 ~ 5 min, α ~ 0.3-0.4 for Grade 91 at 500-600°C
        """
        t0 = 5.0
        alpha = 0.30 + 0.0005 * (T_C - 500)  # increases with temperature
        alpha = np.clip(alpha, 0.25, 0.50)
        reduction = (1 + hold_time_min / t0) ** (-alpha)
        return pure_fatigue_life * reduction

    def generate_envelope_curve(self, n_points=100):
        """Generate smooth envelope curve for plotting."""
        Df = np.linspace(0, 1, n_points)
        Dc = np.zeros_like(Df)
        for i, df in enumerate(Df):
            if df >= 0.1:
                Dc[i] = 0.01 * (1 - df) / 0.9
            else:
                Dc[i] = 0.01 + 0.99 * (0.1 - df) / 0.1
        return Df, Dc
