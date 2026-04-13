"""
database.py — Data loading, schema validation, querying, and NQA-1 traceability.

All data carries source references, heat IDs, and qualification flags
for compliance with ASME NQA-1-2015 data qualification principles.

DATA PROVENANCE
---------------
All data in this database is derived from published material property
correlations for Grade 91 (9Cr-1Mo-V-Nb) steel. Data generation is
documented in generate_literature_data.py. Sources include:

  - NIMS Creep Data Sheet No. 43A (Sawada et al., 2025)
  - ORNL/TM-12840 (Swindeman & Santella, 1998)
  - Kimura et al. (2009) — Mater. Sci. Eng. A
  - Fournier et al. (2008) — Int. J. Fatigue
  - Onizawa et al. (2013) — Nucl. Eng. Des.
  - ASME Section II Part D (2023)

See docs/methodology.md for full documentation.
"""

import csv
import json
import numpy as np
from pathlib import Path
from dataclasses import dataclass, asdict

# CSV files in data/ directory (created by data/generate_literature_data.py)
CSV_DIR = Path(__file__).resolve().parent.parent / "data"
# Output CSVs saved here during pipeline export
DATA_DIR = CSV_DIR


# ─────────────────────────────────────────────────────────────────────────────
# Data Record Schemas
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TensileRecord:
    source: str
    source_table: str
    heat_id: str
    product_form: str
    condition: str
    test_temp_C: float
    yield_strength_MPa: float
    ultimate_strength_MPa: float
    elongation_pct: float
    reduction_area_pct: float
    strain_rate_per_s: float = 0.001
    data_qualified: bool = True
    qualification_notes: str = ""


@dataclass
class CreepRecord:
    source: str
    source_table: str
    heat_id: str
    product_form: str
    condition: str
    test_temp_C: float
    stress_MPa: float
    rupture_time_hr: float
    min_creep_rate_per_hr: float = 0.0
    elongation_at_rupture_pct: float = 0.0
    data_qualified: bool = True
    qualification_notes: str = ""


@dataclass
class FatigueRecord:
    source: str
    source_table: str
    heat_id: str
    condition: str
    test_temp_C: float
    strain_range_pct: float
    cycles_to_failure: int
    hold_time_min: float = 0.0
    waveform: str = "triangular"
    data_qualified: bool = True
    qualification_notes: str = ""


# ─────────────────────────────────────────────────────────────────────────────
# Source Registry
# ─────────────────────────────────────────────────────────────────────────────

SOURCES = {
    "NIMS-CDS-43A": {
        "title": "Creep data sheet for 9Cr-1Mo-V-Nb steel tubes, plates and pipe",
        "authors": "Sawada, K. et al.",
        "institution": "National Institute for Materials Science, Japan",
        "journal": "Science and Technology of Advanced Materials: Methods",
        "year": 2025,
        "volume": "5(1)",
        "doi": "10.1080/27660400.2025.2588872",
        "license": "CC BY 4.0",
        "heats_tested": ["TAF", "TCA", "PAC", "PAD", "PBA", "PBB"],
        "test_standards": ["JIS Z 2271 (Creep)", "JIS Z 2241 (Tensile)",
                           "ASTM E8/E21 (Tensile)", "ASTM E139 (Creep)"],
        "nqa1_status": "qualified",
        "notes": ("Long-term creep data 450-725C up to 100,000+ hours. "
                  "Tensile data RT-750C. Multi-heat dataset for tube, plate, pipe."),
    },
    "ORNL-TM-12840": {
        "title": "A Compilation of Tensile and Creep-Rupture Data for Modified 9Cr-1Mo Steel",
        "authors": "Swindeman, R.W.; Santella, M.L.",
        "institution": "Oak Ridge National Laboratory",
        "year": 1998,
        "test_standards": ["ASTM E8 (Tensile)", "ASTM E139 (Creep)"],
        "nqa1_status": "qualified",
        "notes": "Comprehensive compilation from US national program.",
    },
    "ORNL-TM-2022-2781": {
        "title": "Updated Grade 91 Creep-Fatigue Data Compilation",
        "institution": "Oak Ridge National Laboratory",
        "year": 2022,
        "test_standards": ["ASTM E606 (LCF)", "ASTM E2714 (Creep-Fatigue)"],
        "nqa1_status": "qualified",
        "notes": "Recent compilation supporting ASME Sec III Div 5 code case.",
    },
    "Fournier-2008": {
        "title": "Creep-fatigue-oxidation interactions in a 9Cr-1Mo martensitic steel",
        "authors": "Fournier, B. et al.",
        "journal": "Int. J. Fatigue",
        "year": 2008,
        "volume": "30(10-11)",
        "pages": "1797-1812",
        "test_standards": ["ASTM E606 (LCF)"],
        "nqa1_status": "qualified_with_review",
        "notes": "Peer-reviewed. Strain-controlled LCF. Coffin-Manson parameters published.",
    },
    "Kimura-2009": {
        "title": "Long-term creep deformation property of modified 9Cr-1Mo steel",
        "authors": "Kimura, K.; Kushima, H.; Sawada, K.",
        "journal": "Materials Science and Engineering A",
        "year": 2009,
        "volume": "510-511",
        "pages": "58-63",
        "test_standards": ["JIS Z 2271"],
        "nqa1_status": "qualified",
        "notes": "NIMS long-term data. Documents Monkman-Grant relationship.",
    },
    "Onizawa-2013": {
        "title": "Effect of hold time on LCF and creep-fatigue of Mod. 9Cr-1Mo steel",
        "authors": "Onizawa, T. et al.",
        "journal": "Nuclear Engineering and Design",
        "year": 2013,
        "volume": "257",
        "pages": "109-119",
        "test_standards": ["ASTM E2714"],
        "nqa1_status": "qualified_with_review",
        "notes": "Creep-fatigue with hold times 0-60 min. Hold-time reduction factors.",
    },
    "ASME-SII-D": {
        "title": "ASME Boiler & Pressure Vessel Code Section II Part D: Properties",
        "institution": "ASME International",
        "year": 2023,
        "nqa1_status": "code_minimum",
        "notes": "Code minimum values. Not test data — design allowables.",
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# Database Class
# ─────────────────────────────────────────────────────────────────────────────

class Grade91Database:
    """
    Material property database for Grade 91 (9Cr-1Mo-V-Nb) steel.

    Loads literature-derived data from CSV files generated by
    generate_literature_data.py. All data traces to published sources
    (NIMS CDS 43A, ORNL, Fournier 2008, Kimura 2009, Onizawa 2013).

    Supports querying, filtering, and data qualification tracking.
    """

    def __init__(self):
        self.tensile = self._load_csv(CSV_DIR, "tensile_data.csv", TensileRecord)
        self.creep = self._load_csv(CSV_DIR, "creep_data.csv", CreepRecord)
        self.fatigue = self._load_csv(CSV_DIR, "fatigue_data.csv", FatigueRecord)

        self.sources = SOURCES

    def summary(self):
        """Print database summary."""
        n_t = len(self.tensile)
        n_c = len(self.creep)
        n_f_pure = len([r for r in self.fatigue if r.hold_time_min == 0])
        n_f_cf = len([r for r in self.fatigue if r.hold_time_min > 0])

        t_range_t = sorted(set(r.test_temp_C for r in self.tensile))
        t_range_c = sorted(set(r.test_temp_C for r in self.creep))

        print("=" * 65)
        print("  Grade 91 (9Cr-1Mo-V-Nb) Material Property Database")
        print("=" * 65)
        print(f"  Tensile records:       {n_t:>5d}  ({t_range_t[0]:.0f}"
              f"–{t_range_t[-1]:.0f}°C)")
        print(f"  Creep rupture records: {n_c:>5d}  ({t_range_c[0]:.0f}"
              f"–{t_range_c[-1]:.0f}°C)")
        print(f"  Pure fatigue records:  {n_f_pure:>5d}")
        print(f"  Creep-fatigue records: {n_f_cf:>5d}")
        print(f"  Total records:         {n_t + n_c + n_f_pure + n_f_cf:>5d}")
        print(f"  Sources:               {len(self.sources):>5d}")
        print(f"\n  Qualified (NQA-1):")
        q_t = sum(1 for r in self.tensile if r.data_qualified)
        q_c = sum(1 for r in self.creep if r.data_qualified)
        q_f = sum(1 for r in self.fatigue if r.data_qualified)
        print(f"    Tensile:  {q_t}/{n_t}")
        print(f"    Creep:    {q_c}/{n_c}")
        print(f"    Fatigue:  {q_f}/{n_f_pure + n_f_cf}")
        print("=" * 65)

    def query_tensile(self, temp_C=None, heat_id=None, qualified_only=True):
        """Filter tensile records."""
        return self._filter(self.tensile, temp_C, heat_id, qualified_only)

    def query_creep(self, temp_C=None, heat_id=None, qualified_only=True):
        """Filter creep records."""
        return self._filter(self.creep, temp_C, heat_id, qualified_only)

    def query_fatigue(self, temp_C=None, hold_time_min=None,
                      qualified_only=True):
        """Filter fatigue records."""
        records = self.fatigue
        if qualified_only:
            records = [r for r in records if r.data_qualified]
        if temp_C is not None:
            records = [r for r in records if r.test_temp_C == temp_C]
        if hold_time_min is not None:
            records = [r for r in records if r.hold_time_min == hold_time_min]
        return records

    def get_creep_arrays(self, qualified_only=True):
        """Return numpy arrays for creep modeling."""
        recs = self.query_creep(qualified_only=qualified_only)
        T = np.array([r.test_temp_C for r in recs])
        sigma = np.array([r.stress_MPa for r in recs])
        t_r = np.array([r.rupture_time_hr for r in recs])
        return T, sigma, t_r

    def get_tensile_arrays(self, prop="yield_strength_MPa",
                           qualified_only=True):
        """Return (temperature, property) arrays."""
        recs = self.query_tensile(qualified_only=qualified_only)
        T = np.array([r.test_temp_C for r in recs])
        vals = np.array([getattr(r, prop) for r in recs])
        return T, vals

    def get_fatigue_arrays(self, temp_C, hold_time_min=0,
                           qualified_only=True):
        """Return (strain_range, cycles) arrays."""
        recs = self.query_fatigue(temp_C=temp_C,
                                  hold_time_min=hold_time_min,
                                  qualified_only=qualified_only)
        sr = np.array([r.strain_range_pct for r in recs])
        Nf = np.array([r.cycles_to_failure for r in recs])
        return sr, Nf

    def save_csv(self, output_dir=None):
        """Save all data to CSV files with full traceability."""
        out = Path(output_dir) if output_dir else DATA_DIR
        out.mkdir(parents=True, exist_ok=True)

        self._write_csv(self.tensile, out / "tensile_data.csv")
        self._write_csv(self.creep, out / "creep_data.csv")
        self._write_csv(self.fatigue, out / "fatigue_data.csv")

        with open(out / "sources.json", "w") as f:
            json.dump(self.sources, f, indent=2)

        print(f"  Saved to {out}/")

    # ── Private helpers ──────────────────────────────────────────────────

    @staticmethod
    def _filter(records, temp_C, heat_id, qualified_only):
        if qualified_only:
            records = [r for r in records if r.data_qualified]
        if temp_C is not None:
            records = [r for r in records if r.test_temp_C == temp_C]
        if heat_id is not None:
            records = [r for r in records if r.heat_id == heat_id]
        return records

    @staticmethod
    def _write_csv(records, path):
        if not records:
            return
        fields = list(asdict(records[0]).keys())
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for r in records:
                writer.writerow(asdict(r))

    @staticmethod
    def _load_csv(directory, filename, record_class):
        path = Path(directory) / filename
        records = []
        with open(path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Type conversion
                for key, val in row.items():
                    if val in ("True", "False"):
                        row[key] = val == "True"
                    else:
                        try:
                            row[key] = float(val)
                            if row[key] == int(row[key]) and "pct" not in key:
                                row[key] = int(row[key])
                        except (ValueError, OverflowError):
                            pass
                records.append(record_class(**row))
        return records
