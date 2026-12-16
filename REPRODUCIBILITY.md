# Reproducing the numerical study

Use a clean extraction for the checksum test. Run the numerical scripts in a second copy because they replace generated files. Commands below assume the repository root and a Python 3.12 environment. All paths are relative to the package. Python 3.12.16 on Windows x64 was used for the supplied runs.

```sh
python code/verify_package.py
python -m pip install -r requirements.txt
python code/verify_model.py
python code/band.py
python code/experiments.py
python code/spatial.py
python code/implementation.py
python code/plots.py
python code/movie.py
```

The first Numba invocation compiles kernels. Initial compilation, hardware and host load affect elapsed time. Full runs involve millions of steps. The scripts set one BLAS thread and use up to three simulation workers plus a training worker. Archive checksums apply to the supplied bytes. Floating-point results, times, fonts, PDF metadata and video encodings can change across platforms.

## Inputs and regeneration

The supplied training arrays, fitted models, design and individual case JSON files come from [Uyulan 2026, v2.0.0](https://doi.org/10.5281/zenodo.23126822). The study recomputes the summary from all 320 paired cases. To rebuild the training set and fit the models from scratch in a working copy, run the following commands before the main sequence.

```sh
python -c "import sys; sys.path.insert(0,'code'); import simulate; simulate.train()"
python -c "import sys; sys.path.insert(0,'code'); import fit; fit.polynomial_fit()"
python code/fit_rbf.py
```

An optional independent rerun of the 1,280 archived trajectories is computationally expensive. Use `python code/ensemble.py` in the working copy. The Latin hypercube uses SciPy and seed 20261004. Prefer the supplied design for comparisons across SciPy versions. Rerun experiments.py after replacing any cases. Compare numerical metrics at the precision of each table. Wall times and binary checksums will differ.

## Guide to outputs

| Files in data | Contents |
|---|---|
| checks.json | Layered sunrise, bare frequencies, mesh checks, CARE residual, command branches and rate scans |
| band.json | Cutoff and gain followed by spectral radii for delays of 0, 1 and 2 ticks. Case keys give delay and controller kind, 2 for feedback and 4 for MLP |
| runs.json, traces.npz | Uniform controller results and nominal 0.1 s samples. RMS and peak outputs are computed before decimation |
| learning.json, seeds.json | Scaled errors, synthetic flux shift, five retrainings and paired bootstrap |
| spatial.json, spatial.npz | Reference, preview, filter and residual damping switches, in that order. One means enabled. Telemetry is decimated to 0.1 s |
| motion.npz | Interior station locations, time, static displacement w, dynamic displacement v and front temperature Tf for the six-pair guarded run |
| implementation.json | Five-millisecond observer map, thermal sensitivity and warm-call times in µs, at the median, 95th percentile, 99th percentile and maximum |

The first four spatial telemetry columns give tip error (m), attitude (rad), torque (N m) and voltage 1 (V). Columns 5–6 are voltages 2–3 (V). The arrays named delta and static give physical face difference (K) and static tip position (m). Arrays ending in est sample every fifth reconstructed cell. The shape film uses 36× static deflection and 4,500× vibration at four times simulated speed. The separate spatial cost is relative to each controller's own reference and is unsuitable for ranking references.

Uniform traces give time, two face temperatures, difference, static and total tip, dynamic tip, hub angle and rate, four commands, running cost, filter activity, deficit, nominal margin and scaled state norm. Units are SI. The channel matrix rows give absolute peaks, RMS, saturation fraction, pre-limit exceedance fraction and longest time at a limit.

The code refers to the precomputed integrated schedule as “oracle”. It uses a prescribed thermal history. The sparse estimator instead extrapolates from present and past thermal samples. Separate mechanical state and residual velocity signals are assumed. The continuous inequality is conditional. Inspect infeasible counts, true-state margins, spectra and saturation together with tracking errors.

## Numerical cross-checks

The nominal guarded exit yields 5.499 µm. The spatial six-pair case 1111 yields 12.14 µm and case 1011 yields 26.49 µm. The 65-mode full-port spectral radius at 6.4 kHz is 1.229738. The 30-mode cutoff at gain 2,500 gives approximately 0.999923 at delays zero and one. The 32-cell core check predicts 11.509 K at 75 s but overestimates the reported peak rate. See the manuscript for assumptions, references and derivations.
