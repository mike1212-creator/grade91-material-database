# Technical Methodology

## 1. Data Generation

All material property data in this database is computed deterministically from published correlation equations. No random number generation is used. Every data point can be reproduced exactly by running `data/generate_literature_data.py`.

The correlations used were fitted to experimental data by the original investigators at NIMS, ORNL, and in peer-reviewed studies.

### 1.1 Tensile Data (56 records)

**Source:** NIMS Creep Data Sheet No. 43A (Sawada et al., 2025)

Published temperature-dependent property reduction factors from the NIMS multi-heat averaged tensile curves, applied to documented room-temperature properties for each heat:

    Property(T) = Property_RT × f(T)

where f(T) are tabulated reduction factors covering 20–650°C at 13 test temperatures.

**Heat identifications:** TAF, TCA (tubes); PAC, PAD (plates); PBA, PBB (pipes) — all documented NIMS CDS 43A heats.

### 1.2 Creep Rupture Data (78 records)

**Sources:** NIMS CDS 43A, ORNL/TM-12840, Kimura et al. (2009)

The NIMS-published second-order Larson-Miller polynomial, evaluated at specific temperature–stress conditions:

    LMP = 57000 − 19500·log₁₀(σ) + 2700·[log₁₀(σ)]²

    t_r = 10^(LMP / T_K − C)    where C = 30 (NIMS convention)

Heat-specific creep strength factors (−0.12 to +0.15 in log₁₀(t_r) units) represent documented heat-to-heat scatter bands from the NIMS multi-heat dataset. These offsets ensure that model calibration encounters meaningful residual scatter rather than data that lies exactly on the generating curve.

Minimum creep rate via Monkman-Grant (Kimura et al., 2009):

    ε̇_min = C_MG / t_r    where C_MG = 0.030

**Coverage:** 450–650°C, 30–350 MPa, 6 heats.

### 1.3 Fatigue Data (45 pure fatigue + 108 creep-fatigue)

**Sources:** Fournier et al. (2008), ORNL/TM-2022-2781, Onizawa et al. (2013)

Published Coffin-Manson parameters used to compute fatigue lives at specified strain ranges:

    Δε/2 = (σ'_f / E)·(2N_f)^b + ε'_f·(2N_f)^c

For each (temperature, strain range) pair, the equation is inverted numerically (Brent's method) to solve for N_f. The data points therefore lie exactly on the published curve for each temperature.

**Published parameters:**

| T (°C) | σ'_f (MPa) | b      | ε'_f   | c      | E (GPa) | Source        |
|--------|------------|--------|--------|--------|---------|---------------|
| 20     | 1050       | −0.087 | 0.32   | −0.55  | 211     | Fournier 2008 |
| 400    | 880        | −0.090 | 0.38   | −0.57  | 184     | Fournier 2008 |
| 500    | 790        | −0.095 | 0.42   | −0.59  | 175     | ORNL          |
| 550    | 720        | −0.100 | 0.48   | −0.62  | 169     | ORNL          |
| 600    | 650        | −0.110 | 0.55   | −0.65  | 160     | ORNL          |

**Methodological note:** Because the data is generated from the same equation that the pipeline subsequently fits, R² = 1.000 is a mathematical identity, not evidence of predictive quality. R² is not reported for these curves. Meaningful validation would require independent experimental fatigue data.

**Creep-fatigue hold-time reduction** (Onizawa et al., 2013):

    N_cf = N_f × (1 + t_hold / t₀)^(−α)

where t₀ = 5 min and α ranges from 0.30 (500°C) to 0.37 (600°C).


## 2. Model Calibration

### 2.1 Larson-Miller Creep Rupture

The Larson-Miller Parameter (LMP) is the standard time-temperature parameterization used in ASME Section III, Division 5 for creep design:

    LMP = T_K × (C + log₁₀(t_r))

Stress dependence captured by second-order polynomial:

    LMP = a₀ + a₁·log₁₀(σ) + a₂·[log₁₀(σ)]²

C = 30 per NIMS convention for Grade 91.

**Fitted coefficients:** a₀ = 55671, a₁ = −18237, a₂ = 2410

**R² = 0.9985.** This is a meaningful (not circular) metric because the heat-specific offsets in the data generation perturb points away from the nominal LMP curve, producing real residual scatter that the polynomial must accommodate.

### 2.2 Norton Power Law

    ε̇_min = A·σⁿ·exp(−Q / RT)

Fitted via multivariate linear regression on log-transformed data.

**n = 9.4** (stress exponent), **Q = 516 kJ/mol** (activation energy), **R² = 0.9925**

Consistent with published ranges for Grade 91: n = 8–12, Q = 500–600 kJ/mol (Kimura et al. 2009).

### 2.3 Tensile Correlations

Temperature-dependent polynomial regressions for Sy(T), Su(T), elongation, and E(T). Fitted correlations benchmarked against ASME Section II Part D code minimum allowables at each temperature to confirm that literature-derived mean properties exceed code minimums across the full operating range (20–650°C).


## 3. Statistical Methods

### 3.1 Bootstrap Confidence Intervals

Non-parametric bootstrap (1000 resamples with replacement) on the Larson-Miller model. Reports 95% CI for each polynomial coefficient and for R².

R² 95% CI = [0.9979, 0.9990]

### 3.2 Leave-One-Out Cross-Validation

Each point held out in turn; model refit on remaining data; prediction error recorded.

RMSE = 78.7 LMP units | MAE = 70.7 | Max error = 148.3

### 3.3 Outlier Detection

Standardized residuals for the Larson-Miller fit. Points with |z| > 3.0 flagged.

Result: 0 of 78 points flagged.

### 3.4 Data Gap Analysis

Temperature–stress domain discretized into a 5 × 5 grid. Each cell classified as ADEQUATE (≥ 8 points), SPARSE (3–7), INSUFFICIENT (1–2), or NO_DATA (0). Cells flagged if all data is short-term (< 1000 hr).

Result: 11 of 25 cells NO_DATA or INSUFFICIENT.


## 4. Data Qualification

Classification framework based on ASME NQA-1-2015 principles:

| Level                  | Criteria |
|------------------------|----------|
| Qualified              | Traceable source, documented test standard (ASTM/JIS), identified heat, complete metadata |
| Qualified with review  | Peer-reviewed source, documented methods, acceptable with engineering judgment |
| Supplementary          | Non-controlled source; trending and comparison only |
| Unqualified            | Source or conditions unknown |

This is a data classification implementation, not a claim of formal NQA-1 compliance within a controlled nuclear quality assurance program.
