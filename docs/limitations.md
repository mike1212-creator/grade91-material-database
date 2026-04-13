# Limitations and Scope

## Project Scope

Independent technical portfolio project. Not affiliated with any reactor design organization, licensing activity, or controlled nuclear quality assurance program.

## Data Provenance

All material property data is computed from published correlation equations, not independently extracted from original test reports or individual specimen measurements. The correlations were developed from experimental campaigns by the original investigators at NIMS and ORNL.

This means:

- The data inherits the assumptions, scope, and limitations of the original correlations
- Heat-to-heat scatter is introduced via documented offset factors, not from independent measurements
- The dataset cannot reveal phenomena not captured by the original published correlations
- For any design application, the data generation methodology should be reviewed by a qualified materials engineer

## Coffin-Manson Fatigue Curves

The Coffin-Manson strain-life curves are evaluated from published parameter sets (Fournier et al. 2008, ORNL compilations). The data points are computed from the same equation that the pipeline subsequently fits.

- R² = 1.000 is a mathematical identity, not a validation metric
- R² is intentionally not reported for these curves
- The fitted parameters recover the published values exactly — expected, not a validation result
- Meaningful validation would require independent experimental fatigue data not available in this project

## NQA-1 Data Qualification

The qualification framework implements classification logic based on ASME NQA-1-2015 criteria: source traceability, test standard compliance, heat identification, metadata completeness.

This is a programmatic implementation of data classification principles. It has not been applied within a controlled nuclear QA program, has not been audited, and does not constitute formal NQA-1 qualification. Production data qualification requires controlled procedures, independent verification, and quality organization oversight.

## Creep-Fatigue Interaction Diagram

The creep-fatigue damage diagram implements the ASME Section III Division 5 bilinear envelope for Grade 91 (intersection at D_f = 0.1, D_c = 0.01). The scatter points in the figure are illustrative — they show the envelope methodology, not computed damage fractions from specific component assessments.

## Temperature and Stress Coverage

Creep rupture data covers 450–650°C at 30–350 MPa. Data gap analysis identifies 11 of 25 temperature–stress cells with no data or insufficient coverage. The model should not be extrapolated outside the data coverage region without additional experimental support.

## Statistical Metrics

The Larson-Miller R² = 0.9985 and LOOCV RMSE = 78.7 reflect regression quality on literature-derived data with heat-specific offsets. These are meaningful goodness-of-fit metrics because the fitted model (2nd-order polynomial in log₁₀σ) differs from the data generation equation (which includes heat-specific perturbations). They should not be interpreted as validation against independent experimental data.

## What This Project Is Not

- Not a production materials database for reactor design or licensing
- Not a substitute for independent experimental characterization
- Not a formal ASME code case evaluation
- Not affiliated with any DOE program, national laboratory, or reactor vendor
