"""Fit the error model of the assignment confidence (``SIM_V4_DUALHEAD``).

The constants of ``chirpdetector.pipeline.assign.SIM_V4_DUALHEAD`` (Student-t,
``nu`` 1.724, scale 1.516 Hz, location 0) were fitted on 2026-11-13, while the
production pipeline was built, by a transient script
(``/tmp/pipebench/fit_error.py``) and typed into ``assign.py``; the script was
lost with ``/tmp``. This is that script, recovered from the session log, with
two changes: the calibration check runs through ``ErrorModel.posterior`` (the
code the pipeline uses) instead of a copy of its formula, and it checks the
deployed model (location 0) as well as the free-location fit the original
checked. It reproduces the constants exactly.

Data: ``sim_v4_test_emitter_candidates.parquet`` in
``/mnt/data1/chirp_v2/detections/calibration/`` (README.md there): one row per
true-positive prediction of the deployed dual head (weights ``9fcdef3c``) on
the held-out sim_v4 test scenes and per track live at its onset.

- Error: ``emitter_hz - track_hz_pre`` on the true emitter's track
  (``track_hz_pre``: median of the track in ``[onset - 1 s, onset - 0.05 s]``),
  for the 8,799 true positives with a finite baseline.
- Fit: Student-t, location fixed at 0 (``scipy.stats.t.fit(e, floc=0)``).
- Check: the posterior of the nearest track against whether it is the true
  emitter (``p_untracked`` 0, 0.01 and 0.05; band 1000 Hz), expected
  calibration error in 10 equal bins.

Usage (from the repository root)::

    uv run python scripts/fit_assign_error_model.py [CANDIDATES.parquet]

Exits with status 1 if the fit does not reproduce ``SIM_V4_DUALHEAD`` to three
decimals.
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from chirpdetector.pipeline.assign import SIM_V4_DUALHEAD, ErrorModel

CANDIDATES = Path(
    "/mnt/data1/chirp_v2/detections/calibration/sim_v4_test_emitter_candidates.parquet"
)
KEY = ["recording", "pred_row"]
TOLERANCES_HZ = (5, 8, 10, 15, 20, 30, 50)
P_UNTRACKED = (0.0, 0.01, 0.05)


def emitter_errors(candidates: pd.DataFrame) -> np.ndarray:
    """``emitter_hz - track_hz_pre`` on the true emitter's track."""
    true = candidates[candidates.is_true & np.isfinite(candidates.track_hz_pre)]
    return (true.emitter_hz - true.track_hz_pre).to_numpy(dtype=np.float64)


def nearest_track_confidence(
    candidates: pd.DataFrame, model: ErrorModel
) -> pd.DataFrame:
    """Posterior of the nearest live track per true positive, and its truth."""
    c = candidates[np.isfinite(candidates.track_hz_pre)].copy()
    c["err"] = c.emitter_hz - c.track_hz_pre
    c["k"] = c.groupby(KEY, sort=True).cumcount()
    err = c.pivot(index=KEY, columns="k", values="err").to_numpy(dtype=np.float64)
    true = c.pivot(index=KEY, columns="k", values="is_true").to_numpy()
    post = model.posterior(err)
    rows = np.arange(len(err))
    nearest = np.nanargmin(np.abs(err), axis=1)
    return pd.DataFrame(
        {
            "conf": post[rows, nearest],
            "correct": true[rows, nearest].astype(bool),
        }
    )


def calibration_error(r: pd.DataFrame, n_bins: int = 10) -> float:
    """Expected calibration error over ``n_bins`` equal confidence bins."""
    bins = np.clip((r.conf * n_bins).astype(int), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(r.correct[m].mean() - r.conf[m].mean())
    return float(ece)


def report_calibration(candidates: pd.DataFrame, model: ErrorModel) -> None:
    for pu in P_UNTRACKED:
        r = nearest_track_confidence(
            candidates, dataclasses.replace(model, p_untracked=pu)
        )
        print(
            f"  p_untracked {pu:<4}: n {len(r)}, accuracy {r.correct.mean():.4f}, "
            f"mean confidence {r.conf.mean():.4f}, ECE {calibration_error(r):.4f}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("candidates", nargs="?", type=Path, default=CANDIDATES)
    args = parser.parse_args(argv)
    candidates = pd.read_parquet(args.candidates)

    e = emitter_errors(candidates)
    q = np.quantile(np.abs(e), [0.5, 0.9, 0.95, 0.99, 0.995, 0.999])
    print(f"n {len(e)}; signed median {np.median(e):.3f} Hz, mean {e.mean():.3f} Hz")
    print(f"|e| quantiles 50/90/95/99/99.5/99.9%: {np.array2string(q, precision=2)} Hz")
    for tol in TOLERANCES_HZ:
        print(f"|e| <= {tol} Hz: {np.mean(np.abs(e) <= tol):.4f}")

    nu_free, loc_free, scale_free = stats.t.fit(e)
    nu, _, scale = stats.t.fit(e, floc=0)
    print(
        f"Student-t, free location: nu {nu_free:.3f}, loc {loc_free:.3f} Hz, "
        f"scale {scale_free:.3f} Hz"
    )
    print(f"Student-t, location 0:    nu {nu:.3f}, scale {scale:.3f} Hz")

    deployed = dataclasses.replace(SIM_V4_DUALHEAD, nu=nu, scale_hz=scale)
    print("Calibration, location 0 (the deployed model):")
    report_calibration(candidates, deployed)
    print("Calibration, free location (what the original script checked):")
    report_calibration(
        candidates,
        dataclasses.replace(deployed, nu=nu_free, loc_hz=loc_free, scale_hz=scale_free),
    )

    matches = (round(nu, 3), round(scale, 3)) == (
        SIM_V4_DUALHEAD.nu,
        SIM_V4_DUALHEAD.scale_hz,
    )
    print(
        "reproduces SIM_V4_DUALHEAD"
        if matches
        else f"does NOT reproduce SIM_V4_DUALHEAD (nu {SIM_V4_DUALHEAD.nu}, "
        f"scale {SIM_V4_DUALHEAD.scale_hz} Hz)"
    )
    return 0 if matches else 1


if __name__ == "__main__":
    raise SystemExit(main())
