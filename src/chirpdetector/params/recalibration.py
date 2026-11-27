"""Refit a decoder's calibration without the boxes of some templates.

`chirpdetector.params.training.train_params` fits the calibration
(`chirpdetector.params.calibration`) on the validation boxes and keeps its
exact input, ``RUN/val_predictions.parquet``: per box the true value, the
decoder's raw mean and raw sigma (model space). `recalibrate_run` refits the
calibration from that file without the boxes of the given chirp templates
and writes a new bundle with the *same weights*: the network is unchanged,
only the inverse bias curves, the sigma factors and the ``uncertain``
thresholds (`chirpdetector.params.inference`) are refitted.

Use it for templates found faulty after training. Template library v4 holds
three chirp-chamber templates (61, 1598, 391) whose zero-crossing frequency
trace reads twice the baseline EODf during the chirp, an octave error
(plateau / baseline 1.006-1.014; every other big template 0.2-0.78). Fish-first
equalisation drew them into ~1 % of the simulated chirps. Template 1598 is in
the validation split and alone set the top knot of the high-sigma height
curve (true 786 Hz at a raw 492 Hz), which stretched the calibrated height of
poorly seen big chirps by up to 1.6x.

Before refitting, `recalibrate_run` refits on all rows and requires the
bundle's calibration and ``uncertain`` thresholds back exactly; otherwise the
file is not that bundle's calibration input and it refuses. The new bundle
keeps the source's training record and adds ``training.recalibration``: the
source bundle (path, weights sha256, creation time), the excluded templates
with their number of boxes, the reason, the time and the code state.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from chirpdetector.params.bundle import (
    ParamsBundle,
    load_params_bundle,
    write_params_bundle,
)
from chirpdetector.params.calibration import (
    CalibrationConfig,
    ParamCalibration,
    fit_calibration,
)
from chirpdetector.params.truth import PARAMETERS

__all__ = ["VAL_PREDICTIONS_FILE", "recalibrate_run"]

VAL_PREDICTIONS_FILE = "val_predictions.parquet"
_PROVENANCE_KEYS = ("n", "sigma_strata")  # added by fit_calibration itself


def _columns(predictions: pd.DataFrame, prefix: str) -> npt.NDArray[np.float64]:
    return predictions[[f"{prefix}_{p}" for p in PARAMETERS]].to_numpy(np.float64)


def _calibration_config(training: Mapping[str, Any]) -> CalibrationConfig:
    stored = dict(training["config"]["calibration"])
    names = {f.name for f in fields(CalibrationConfig)}
    return CalibrationConfig(**{k: v for k, v in stored.items() if k in names})


def _fit(
    true_log: npt.NDArray[np.float64],
    mean_log: npt.NDArray[np.float64],
    sigma_log: npt.NDArray[np.float64],
    config: CalibrationConfig,
    fitted_on: Mapping[str, Any],
) -> tuple[ParamCalibration, dict[str, float]]:
    """Calibration and ``uncertain`` thresholds, as `train_params` fits them."""
    calibration = fit_calibration(
        true_log, mean_log, sigma_log, config, fitted_on=fitted_on
    )
    _, cal_sigma = calibration.apply(mean_log, sigma_log)
    thresholds = {
        p: float(np.nanquantile(cal_sigma[:, j], config.flag_quantile))
        for j, p in enumerate(PARAMETERS)
    }
    return calibration, thresholds


def recalibrate_run(
    run_dir: str | Path,
    out: str | Path,
    *,
    exclude_templates: Sequence[int],
    reason: str,
    bundle: str | Path | None = None,
) -> ParamsBundle:
    """Write a bundle whose calibration is refitted without some templates.

    Parameters
    ----------
    run_dir
        Training run directory (``val_predictions.parquet``; the sample set
        named in the bundle gives each box's template).
    out
        New bundle directory (must not exist or be empty).
    exclude_templates
        Template ids whose validation boxes are left out; each must occur
        among the calibration boxes.
    reason
        Why, stored in the bundle.
    bundle
        Source bundle (default ``RUN/bundle``).

    Returns
    -------
    ParamsBundle
        The new bundle, loaded back and verified.

    Raises
    ------
    ValueError
        The run's validation predictions do not reproduce the bundle's
        calibration, a box has no template, an excluded template has no
        calibration box, or ``reason`` is empty.
    """
    if not reason.strip():
        msg = "give a reason for the recalibration"
        raise ValueError(msg)
    from chirpdetector.params.training import _validation_summary
    from chirpdetector.training import provenance

    run_dir = Path(run_dir).resolve()
    source = load_params_bundle(bundle if bundle is not None else run_dir / "bundle")
    predictions = pd.read_parquet(run_dir / VAL_PREDICTIONS_FILE)
    samples = Path(str(source.training["samples_path"])) / "samples.parquet"
    templates = pd.read_parquet(samples, columns=["row", "template_id"])
    rows = predictions.merge(templates, on="row", how="left", validate="one_to_one")
    no_template = rows["template_id"].isna().to_numpy(dtype=bool)
    if no_template.any():
        n = int(np.count_nonzero(no_template))
        msg = f"{n} validation predictions have no template in {samples}"
        raise ValueError(msg)
    template = rows["template_id"].to_numpy(np.int64)
    true_log = _columns(rows, "true_log")
    mean_log = _columns(rows, "mean_log")
    sigma_log = _columns(rows, "sigma_log")
    config = _calibration_config(source.training)
    fitted_on = {
        k: v
        for k, v in source.calibration.fitted_on.items()
        if k not in _PROVENANCE_KEYS
    }

    # the file must be this bundle's calibration input
    again, thresholds = _fit(true_log, mean_log, sigma_log, config, fitted_on)
    stored = {p: float(v) for p, v in source.domain.get("sigma_threshold", {}).items()}
    if again.to_dict() != source.calibration.to_dict() or thresholds != stored:
        msg = (
            f"{run_dir / VAL_PREDICTIONS_FILE} does not reproduce the calibration of "
            f"{source.path}: not its calibration input"
        )
        raise ValueError(msg)

    excluded = sorted({int(t) for t in exclude_templates})
    counts = {t: int(np.count_nonzero(template == t)) for t in excluded}
    missing = [t for t, n in counts.items() if n == 0]
    if missing:
        msg = f"templates {missing} have no calibration box in {run_dir}"
        raise ValueError(msg)
    keep = ~np.isin(template, excluded)
    calibration, thresholds = _fit(
        true_log[keep],
        mean_log[keep],
        sigma_log[keep],
        config,
        {**fitted_on, "excluded_template_ids": excluded},
    )
    cal_mean, _ = calibration.apply(mean_log[keep], sigma_log[keep])
    training = {
        **dict(source.training),
        "n_calibration": int(keep.sum()),
        "validation": _validation_summary(true_log[keep], mean_log[keep], cal_mean),
        "recalibration": {
            "source_bundle": str(source.path),
            "source_weights_sha256": source.weights_sha256,
            "source_created_at": source.created_at,
            "source_validation": source.training.get("validation"),
            "excluded_template_ids": excluded,
            "excluded_boxes": {str(t): n for t, n in counts.items()},
            "n_calibration_before": len(rows),
            "reason": reason,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "code": provenance.code_state(),
        },
    }
    return write_params_bundle(
        out,
        weights=source.path / source.weights_file,
        model=source.model,
        spectrogram=source.spectrogram,
        preprocessing=source.preprocessing,
        crop=source.crop,
        targets=source.targets,
        standardization=source.standardization,
        calibration=calibration,
        domain={**dict(source.domain), "sigma_threshold": thresholds},
        detector=source.detector,
        training=training,
    )
