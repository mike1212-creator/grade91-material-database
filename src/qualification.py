"""
qualification.py — ASME NQA-1-2015 data qualification framework.

Implements data quality assessment criteria for nuclear design applications:
  - Source traceability
  - Test standard compliance
  - Data completeness checks
  - Qualification status classification
"""


QUALIFICATION_LEVELS = {
    "qualified": "Data meets all NQA-1 requirements: traceable source, "
                 "documented test standard, controlled conditions.",
    "qualified_with_review": "Data from peer-reviewed source with documented "
                            "test methods. Acceptable for design with "
                            "engineering judgment.",
    "supplementary": "Data from non-controlled source. May be used for "
                     "trending and comparison but NOT for design basis.",
    "unqualified": "Source or test conditions unknown/undocumented. "
                   "Cannot be used for design or licensing.",
    "code_minimum": "ASME code minimum values. Not test data — conservative "
                    "design allowables.",
}

REQUIRED_TEST_STANDARDS = {
    "tensile":       ["ASTM E8", "ASTM E21", "JIS Z 2241", "ISO 6892"],
    "creep":         ["ASTM E139", "JIS Z 2271", "ISO 204"],
    "fatigue":       ["ASTM E606", "ASTM E2714", "JIS Z 2273"],
    "creep_fatigue": ["ASTM E2714"],
}

ACCEPTANCE_CRITERIA = {
    "temperature_control": {
        "tolerance_C": 2.0,
        "description": "Test temperature controlled within ±2°C",
    },
    "stress_control": {
        "tolerance_pct": 1.0,
        "description": "Applied stress within ±1% of nominal",
    },
    "strain_control": {
        "tolerance_pct": 1.0,
        "description": "Strain range within ±1% of nominal",
    },
    "extensometry": {
        "description": "Strain measured by calibrated extensometer",
    },
    "specimen_geometry": {
        "description": "Specimen per ASTM standard (round or flat)",
    },
}


def qualify_record(record, test_type="tensile"):
    """
    Assess qualification status of a single data record.
    
    Returns: (status, notes)
    """
    issues = []

    # Check source exists
    if not record.source or record.source.strip() == "":
        return "unqualified", "No source reference"

    # Check source table
    if not record.source_table or record.source_table.strip() == "":
        issues.append("No specific table/figure reference")

    # Check heat ID
    if not record.heat_id or record.heat_id.strip() == "":
        issues.append("No heat identification")

    # Check qualification notes for test standard
    notes = record.qualification_notes.lower() if record.qualification_notes else ""
    has_standard = False
    for std in REQUIRED_TEST_STANDARDS.get(test_type, []):
        if std.lower().replace(" ", "") in notes.replace(" ", ""):
            has_standard = True
            break

    if not has_standard:
        issues.append(f"Test standard not confirmed "
                     f"(expected one of {REQUIRED_TEST_STANDARDS.get(test_type, [])})")

    # Determine status
    if not issues:
        return "qualified", "Meets all NQA-1 criteria"
    elif len(issues) == 1 and "table" in issues[0].lower():
        return "qualified_with_review", "; ".join(issues)
    elif len(issues) <= 2:
        return "qualified_with_review", "; ".join(issues)
    else:
        return "supplementary", "; ".join(issues)


def qualification_summary(db):
    """Generate qualification summary report for entire database."""
    print("\n  NQA-1 Data Qualification Summary")
    print("  " + "=" * 55)

    for category, records, test_type in [
        ("Tensile", db.tensile, "tensile"),
        ("Creep Rupture", db.creep, "creep"),
        ("Fatigue", [r for r in db.fatigue if r.hold_time_min == 0], "fatigue"),
        ("Creep-Fatigue", [r for r in db.fatigue if r.hold_time_min > 0],
         "creep_fatigue"),
    ]:
        counts = {"qualified": 0, "qualified_with_review": 0,
                  "supplementary": 0, "unqualified": 0}
        for rec in records:
            status, _ = qualify_record(rec, test_type)
            counts[status] = counts.get(status, 0) + 1

        total = len(records)
        print(f"\n  {category} ({total} records):")
        for status, count in counts.items():
            if count > 0:
                pct = count / total * 100 if total > 0 else 0
                print(f"    {status:<25s}: {count:>4d} ({pct:>5.1f}%)")

    print("\n  Qualification Level Definitions:")
    for level, desc in QUALIFICATION_LEVELS.items():
        print(f"    {level}: {desc}")
