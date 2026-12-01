# chirpdetector documentation

Detect the chirps of wave-type weakly electric fish in multi-electrode grid
recordings, assign each chirp to the fish that emitted it, and measure its
height, duration and undershoot.

```sh
uv pip install "git+https://github.com/weygoldt/chirpdetector"
chirpdetector run --out detections /path/to/recording
```

Back to the [project README](../README.md).

## How it works

```text
recording (raw, any sampling rate)          wavetracker tracks
   |                                              |
   v                                              |
click removal (>= 9 electrodes)                   |
   |                                              |
   v                                              |
linear-frequency spectrogram (205-ms window),     |
500-1500 Hz, 3.2-s tiles                          |
   |                                              |
   v                                              v
dual-head RT-DETRv2: box + emitter EODf ---> nearest live track = emitter,
   |                                          with a confidence
   v
chirp-parameter decoder: height, FWHM, 10 % width, undershoot (calibrated)
   |
   v
post-processing: harmonic copies, duplicates (flagged, not hidden)
   |
   v
chirps_rtdetr.parquet, legacy arrays, meta.json, QC report, windows
```

The detector and the decoder are trained on simulated scenes from
[gridtools](https://github.com/weygoldt/gridtools): real chirp templates
on simulated fish, mixed into real background recordings, with exact
ground truth. They are evaluated on hand-labelled real recordings, on
held-out simulations of new fish, and against a human labeller.

## Pages

Getting started

- [Installation](installation.md): uv and pip, extras, GPU memory
- [Quickstart](quickstart.md): the pipeline on a recording
- [Pretrained models](models.md): the released detector and decoder, cache, offline use, bundles

Detecting chirps

- [The production pipeline](pipeline.md): `chirpdetector run`, run config, outputs, chirp table, legacy arrays, QC, windows, assignment
- [Python API](api.md): `predict_span`, bundles, spectrograms, reading the outputs
- [Post-processing](postprocessing.md): harmonic copies, duplicates, re-attribution
- [Chirp parameters](decoder.md): height, FWHM, 10 % width, undershoot; calibration
- [Click removal](clicks.md): the electrode-coincidence guard

Training and evaluation

- [Detector datasets](datasets.md): from simulated scenes and hand-labelled recordings
- [Training a detector](training.md): dual-head (default) and YOLO26
- [Training the decoder](decoder-training.md): samples, calibration, evaluation report
- [Evaluation](evaluation.md): matching rule, metrics, showcase

Labelling

- [Labelling chirps and emitters](labelling.md): `label-emitters`, both frontends, keys, candidates, blind mode, SSH
- [Human against model](benchmark.md): `label-benchmark`

Background and reference

- [Design notes](design.md): why linear frequency, footprint boxes, the emitter head, calibration
- [Limitations](limitations.md): what the evaluation shows and what not
- [Command line](cli.md): every command and environment variable
- [Development](development.md): tests and checks

## Performance of the released models

`models-v2` is the default (one spectrogram window), `models-v1` the default
of chirpdetector 2.0.0 (three windows). Both are scored the same way.

| test | models-v2 | models-v1 | YOLO26s (box only) | v1 (2024) |
|---|---|---|---|---|
| hand-labelled real recordings, 365 chirps, precision / recall / F1 at 0.5 | 0.940 / 0.992 / 0.965 | 0.938 / 0.992 / 0.964 | 0.947 / 0.984 / 0.965 | 1.000 / 0.701 / 0.824 |
| simulated test scenes, after post-processing | 0.967 / 0.960 / 0.964 | 0.976 / 0.957 / 0.966 | 0.989 / 0.952 / 0.970 | |
| emitter correct (simulated, detected chirps) | 0.929 | 0.921 | | |
| blind benchmark: recall / false alarms / right emitter | 0.978 / 0.022 / 0.901 | 0.963 / 0.090 / 0.868 | 0.974 / 0.049 / – | 0.438 / 0.015 / – |

Decoder, simulated test chirps of unseen fish, median absolute error:
height 10.0 Hz (7.0 %), FWHM 1.13 ms (9.5 %). In the blind benchmark (1,010
simulated items), the expert labeller's recall was 0.924, the false-alarm
rate 0.083, and the right emitter 0.812.
