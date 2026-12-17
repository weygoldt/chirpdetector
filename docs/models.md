# Pretrained models

The default models are the assets of the GitHub release
[`models-v2`](https://github.com/weygoldt/chirpdetector/releases/tag/models-v2)
(chirpdetector 2.1.0 and later):

| name | versioned name | file | what |
|---|---|---|---|
| `detector` | `dualhead-rtdetrv2-r18-single-sim_v4r` | `chirpdetector-dualhead-rtdetrv2-r18-single-sim_v4r.zip` (78 MB) | dual-head RT-DETRv2-r18 on one 0.2048-s spectrogram: chirp boxes and the emitter's baseline EODf (weights sha256 `0ee36061dc93…`) |
| `decoder` | `decoder-dualhead-single-sim_v4r` | `chirpdetector-decoder-dualhead-single-sim_v4r.zip` (3 MB) | chirp-parameter decoder trained on that detector's boxes (weights sha256 `e7df2de876d0…`), with its evaluation report |

`SHA256SUMS` lists the checksums of both files. Each zip holds one
[bundle](#bundles).

## Download and cache

chirpdetector downloads a model the first time it is used and checks it
against the checksums. The cache directory is `$CHIRPDETECTOR_CACHE` if set,
else `$XDG_CACHE_HOME/chirpdetector`, else `~/.cache/chirpdetector`.

```sh
chirpdetector models list                 # names, aliases, sizes, cached or not
chirpdetector models download             # the default models
chirpdetector models download detector    # one (name or alias); --force downloads again
chirpdetector models path decoder         # the bundle directory in the cache (downloads if missing)
```

```text
$ chirpdetector models list
NAME                                  KIND      ALIAS     SIZE     STATUS
dualhead-rtdetrv2-r18-single-sim_v4r  detector  detector  77.7 MB  cached
  dual-head RT-DETRv2-r18 on one 205-ms spectrogram: chirp boxes and the emitter's EOD frequency (trained on sim_v4r)
decoder-dualhead-single-sim_v4r       decoder   decoder   3.1 MB   cached
  chirp-parameter decoder (height, FWHM, width at 10 %, undershoot) for the boxes of dualhead-rtdetrv2-r18-single-sim_v4r
dualhead-rtdetrv2-r18-sim_v4          detector  -         77.6 MB  not downloaded
  previous default: dual-head RT-DETRv2-r18 on three spectrogram windows (trained on sim_v4)
decoder-dualhead-sim_v4               decoder   -         3.3 MB   not downloaded
  previous default: chirp-parameter decoder for the boxes of dualhead-rtdetrv2-r18-sim_v4
cache: /home/USER/.cache/chirpdetector
```

A download goes to a temporary file in the cache; its size and sha256 are
checked, it is unpacked, the bundle's weights are checked against the
published hash, and the directory is moved into place
(`CACHE/<name>/`). Concurrent processes wait for one download. Every use
re-checks the weights' sha256, so a damaged cache is noticed and downloaded
again (or reported, offline).

From Python:

```python
from chirpdetector import pretrained

pretrained.list_models()
bundle_dir = pretrained.download("detector")  # returns the cached bundle directory
pretrained.path("decoder")
```

`"default"` stands for the default model wherever a bundle is expected,
and `"pretrained:NAME"` for any published model (name or alias); only the
string is a reference, `Path("default")` is a directory:

```python
from chirpdetector.bundle import load_bundle
from chirpdetector.inference import predict_span

detector = load_bundle("default")
chirps = predict_span(
    detector, recording, t0, t1, name="rec", tracks=tracks, params="default"
)
```

`load_params_bundle("default")` (in `chirpdetector.params.bundle`) loads
the default decoder. In a run config, `[models] detector` defaults to the
default detector, and `decoder` to the published decoder trained on the
detector's boxes; give bundle directories to use other models, or
`decoder = "none"` to run without the decoder.
`chirpdetector run --out OUT RECORDING` without a config uses both default
models. The resolved config records the versioned names
(`pretrained:dualhead-rtdetrv2-r18-single-sim_v4r`), so a run is never
resumed with another release: after an update to 2.1.0, continue a 2.0.0
run with the [earlier models](#earlier-models) named in its config, or
start a new one.

## Earlier models

The default models of chirpdetector 2.0.0, release
[`models-v1`](https://github.com/weygoldt/chirpdetector/releases/tag/models-v1),
stay available by name; naming the detector selects its decoder too:

```toml
[models]
detector = "pretrained:dualhead-rtdetrv2-r18-sim_v4"   # decoder: decoder-dualhead-sim_v4
```

That detector reads three spectrogram windows (0.2048, 0.0512 and
0.0128 s; weights sha256 `9fcdef3c4371…`). Its decoder (weights sha256
`c0801c565a4b…`) has a calibration that includes one wrong template
([Limitations](limitations.md)).

## Offline use

Download once with `chirpdetector models download`, then set
`CHIRPDETECTOR_OFFLINE=1` (or `true`, `yes`, `on`): chirpdetector then never
touches the network and fails with an error that says where to put a model
that is not cached. Copying the cache directory to another machine (and
pointing `CHIRPDETECTOR_CACHE` at it) works too. Loading and running a
model never uses the network. `CHIRPDETECTOR_MODELS_URL` replaces the
GitHub release as the download location (a mirror: asset `A` is fetched
from `$CHIRPDETECTOR_MODELS_URL/A`).

Or download the zip files from the release page yourself, unzip them
(each holds one bundle directory of the same name) and give the bundle
directories by path:

```toml
[models]
detector = "/models/chirpdetector-dualhead-rtdetrv2-r18-single-sim_v4r"
decoder = "/models/chirpdetector-decoder-dualhead-single-sim_v4r"
```

## Bundles

A bundle is a directory with everything needed to use and trust a set of
weights:

```text
BUNDLE/
  bundle.json     model type and description, class map, spectrogram front end,
                  tiling, preprocessing (click removal), default threshold,
                  training provenance, sha256 of the weights
  weights.pt      the weights
  metrics.json    evaluation of exactly these weights (optional)
```

Loading a bundle recomputes the sha256 of `weights.pt` and refuses a bundle
whose weights differ from the recorded hash, or whose `metrics.json` names
other weights. A decoder bundle records the weight hash of the detector it
was trained on, and the pipeline and `predict_span` refuse to combine it
with another detector (`allow_detector_mismatch` overrides this).

```sh
chirpdetector bundle inspect BUNDLE
```

prints and verifies a bundle. For the released detector:

```text
model       dualhead {"architecture": "rtdetr_v2_r18vd", "input_shape": [224, 640], "image_shape": [205, 640], ...}
weights     weights.pt sha256 0ee36061dc93eac453c349405fa9e7d705ec9278ebc9a98a85093e8bf6396a3b (verified)
classes     ['chirp']
threshold   0.5
front end   windows [0.2048] s, hop 0.005 s, 500-1500 Hz (205 bins), sum over electrodes
tiling      640 x 205 px, 3.2 s per tile, overlap 1 s
...
metrics     none attached
```

Its evaluation is in the [performance
table](README.md#performance-of-the-released-models).

## How the released models were made

- **Detector**: fine-tuned from the COCO checkpoint `PekingU/rtdetr_v2_r18vd`
  on simulated scenes only: 3,340 one-minute scenes (gridtools,
  `train_v4r`: the 3,000 scenes of `models-v1` plus 340 with rapid chirp
  trains; 2,700 for training, 340 for validation and 300 for testing)
  with simulated fish carrying real chirp templates, mixed into real
  multi-electrode background recordings taken from the fish's inactive
  period and screened for chirps. Template sets and background recordings
  are disjoint between training, validation and test. Selected on
  validation fitness (AP x assignment accuracy): epoch 17 of 30, and the
  best of three seeds. Config: `examples/train_dualhead.toml` with the
  changes in its header.
- **Decoder**: trained on that detector's boxes on the same scenes; ground
  truth is the noise-free instantaneous frequency of the emitting fish, one
  value per EOD period. Its calibration leaves out one wrong template of
  the validation split ([Limitations](limitations.md)). Config:
  `examples/train_params.toml`.
