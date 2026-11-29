"""Reproduce labeling problems in the local UCI clone using synthetic data only.

Extract selected functions with AST to avoid executing repository imports, main,
database access, or file exports. This is a code audit, not a cohort validation.
"""
from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.spatial.distance import cdist


ROOT = Path(__file__).resolve().parents[1]
CLONE = ROOT / "MIMIC-sepsis" / "src"


class QuietProgress:
    def __init__(self, *args, **kwargs):
        pass

    def update(self):
        pass


def extract(path: Path, name: str, parent: str | None = None):
    tree = ast.parse(path.read_text())
    nodes = tree.body
    if parent:
        nodes = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == parent).body
    node = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name)
    scope = {
        "np": np, "pd": pd, "cdist": cdist, "interp1d": interp1d,
        "pyprind": SimpleNamespace(ProgBar=QuietProgress),
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope[name]


def main():
    init = CLONE / "init_preprocess.py"
    fmt = CLONE / "format_traj.py"
    infection = extract(init, "find_infection_onset")
    cardio = extract(fmt, "calc_sofa_cv", "calculate_derived_variables")
    resp = extract(fmt, "calc_sofa_resp", "calculate_derived_variables")
    renal = extract(fmt, "calc_sofa_renal", "calculate_derived_variables")
    flag = extract(fmt, "add_sepsis_flag")
    interpolate = extract(fmt, "fixgaps")
    cases = []

    def record(name, observed, expected, rationale):
        cases.append({
            "case": name, "observed": observed, "reference_expectation": expected,
            "deviation_reproduced": observed != expected, "rationale": rationale,
        })

    def pair(ab_hours, culture_hours):
        ab = pd.DataFrame({"stay_id": [1] * len(ab_hours), "starttime": np.array(ab_hours) * 3600})
        cultures = pd.DataFrame({
            "stay_id": [1] * len(culture_hours), "subject_id": [1] * len(culture_hours),
            "charttime": np.array(culture_hours) * 3600,
        })
        with contextlib.redirect_stdout(io.StringIO()):
            result = infection([1], ab, cultures)
        return None if result.empty else float(result.iloc[0]["onset_time"] / 3600)

    record("nearest_culture_hides_valid_pair", pair([100], [125, 70]), 70.0,
           "The nearest culture is 25h after antibiotics (invalid), but a culture 30h before is valid.")
    record("antibiotic_row_order_changes_onset", pair([100, 10], [101, 11]), 10.0,
           "The function stops at the first qualifying antibiotic row rather than sorting/selecting the earliest episode.")
    record("sorted_antibiotics_control", pair([10, 100], [101, 11]), 10.0,
           "Control: sorting these antibiotic rows removes this particular ordering error.")
    record("hypotension_without_vasopressors", int(cardio(pd.Series({"map": 60, "vaso_max": 0}))), 1,
           "Official cardiovascular SOFA gives 1 for MAP <70 with no vasoactive drug, not 2.")
    record("normal_map_on_high_dose_norepinephrine", int(cardio(pd.Series({"map": 80, "vaso_max": 0.2}))), 4,
           "For this example the normalized dose is norepinephrine 0.2 mcg/kg/min; pressor dose takes priority over MAP.")
    record("missing_map_without_vasopressors", int(cardio(pd.Series({"map": np.nan, "vaso_max": 0}))), 0,
           "A zero dose must not be interpreted as low-dose norepinephrine therapy; missing components default to zero in the official total.")
    record("low_pf_without_ventilation", int(resp(pd.Series({"pf_ratio": 150, "mechvent": 0}))), 2,
           "The official MIMIC implementation requires invasive ventilation for respiratory scores 3/4.")
    record("renal_urine_output_ignored_when_creatinine_present", int(renal(pd.Series({"creatinine": 1.0, "uo_step": 0}))), 4,
           "Assume documented anuria over a valid 24h collection; official renal SOFA is 4 even with normal creatinine. A four-hour uo_step alone cannot establish that reference condition.")
    synthetic = pd.DataFrame({"stay_id": [1, 1], "timestamp": [0, 60 * 3600], "sofa_score": [0, 2]})
    with contextlib.redirect_stdout(io.StringIO()):
        actual_flags = flag(synthetic)["sepsis"].tolist()
    record("sofa_outside_infection_window", actual_flags, [0, 0],
           "With the only suspected-infection episode at hour 0, SOFA >=2 at +60h is outside the official -48h/+24h association window; the flag function never checks the episode time.")
    # At <5% missing this concatenated column takes the actual linear-interpolation branch.
    column = np.array([10.0] * 19 + [np.nan, 30.0])
    record("interpolation_crosses_patient_boundary", float(interpolate(column)[19]), None,
           "Let rows 0..19 belong to stay A and row 20 to stay B. Per-stay interpolation leaves A's trailing value missing; a permitted past-only forward fill could use 10, never the interpolated 20 derived from B.")

    # Eight labeling/scoring cases and one interpolation case must expose a deviation;
    # the sorted-antibiotic control must agree. This deliberately verifies a bug audit.
    assert sum(c["deviation_reproduced"] for c in cases) == 9, cases
    report = {
        "scope": "Synthetic function-level audit only; no patient data, network, database or full upstream module execution.",
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (init, fmt)},
        "references": {
            "infection": "https://github.com/MIT-LCP/mimic-code/blob/main/mimic-iv/concepts/sepsis/suspicion_of_infection.sql",
            "sepsis": "https://github.com/MIT-LCP/mimic-code/blob/main/mimic-iv/concepts/sepsis/sepsis3.sql",
            "sofa": "https://github.com/MIT-LCP/mimic-code/blob/main/mimic-iv/concepts/score/sofa.sql",
        },
        "cases": cases,
    }
    destination = ROOT / "report" / "uci_code_audit_examples.json"
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Verified {len(cases)} synthetic cases: 9 deviations and 1 control. Saved {destination.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
