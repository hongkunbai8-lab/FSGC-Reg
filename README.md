# FSGC-Reg

FSGC-Reg estimates a rigid transform from a terrestrial laser scan (TLS) to a UAV laser scan (ULS). The pipeline combines LFA and geometric post-processing, MapCorr, FOCS and multiscale standard GICP.

## Scope

The code archive includes LFA training, six labeled S08 regions from three trees, the training tensors, frozen checkpoints, registration, evaluation and the six comparisons. LFA training and tensor reconstruction can run without the test inputs. EdgeConv is supplied for inference only.

## Getting started

Extract **FSGC-Reg-Minimal.zip** and **FSGC-Reg-inputs.zip** into the same parent directory. Merge their `FSGC-Reg/` folders so `run.py` and `inputs/` sit side by side. The second archive contains the fixed sampled test inputs required for verification, registration and ablations. Full raw surveys are excluded. Use a fresh directory to avoid mixing versions.

Use 64-bit CPython 3.10.6 on Windows. Run these PowerShell commands from the merged `FSGC-Reg` directory. Keep Python assertions enabled.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe verify.py
.\.venv\Scripts\python.exe run.py forestreg --case S03
.\.venv\Scripts\python.exe run.py weiser --case BR03_1/trial09
```

`verify.py` checks the frozen models, training tensors, 16 ForestReg pairs, 15 Weiser units and 150 perturbations. For the remaining examples, `python` denotes the same virtual environment's interpreter. The three core packages at the top of [requirements.txt](requirements.txt) suffice for registration and evaluation. The remaining packages support raw sampling checks, training and comparison methods. The original LFA training used CPU PyTorch 2.8.0+cpu with NumPy 2.0.1 in a separate environment. Registration used NumPy 2.2.6.

### Expected examples

| Case | Selected candidate | RE (°) | TE (m) | PE (m) | Success |
|---|---|---:|---:|---:|---|
| S03 | mapcorr_1 | 0.105117 | 0.035093 | 0.037043 | yes |
| BR03_1/trial09 | mapcorr_5 | 0.142226 | 0.121870 | 0.124807 | yes |

Each completed case writes `final_transform.txt`, `before_refinement_transform.txt`, `result.json`, `registration_summary.json`, `timings.json` and intermediate outputs below `runs/<dataset>/<case>/`. The matrix is 4 × 4, with `x_out = R @ x_in + t` for a column vector. A batch writes `results.csv` and prints the success rate. Use a new `--out` path for each run. Full sweeps require substantial CPU time and space for intermediate clouds.

## Data and protocols

### ForestReg

[Download ForestReg](https://huggingface.co/datasets/lewisciro66/ForestReg). The [split and checksums](protocol/forestreg.csv) assign three local trees in S08 to training. The 16 test pairs are S01–S07 and S09–S17, including S06. Each pair uses 180,000 points per sensor sampled without replacement in sorted index order from normalized LAS files with NumPy seeds 42 for TLS and 43 for ULS. No artificial perturbation is applied. S17 uses the cached reference from the evaluation batch.

### Weiser version 2

[Download Weiser version 2](https://doi.org/10.1594/PANGAEA.942856). The five plots BR02, BR03, BR06, KA10 and SP02 each provide three units. See [observed bounds](protocol/weiser_observed_bounds.csv), [sampling records](protocol/sampling.json) and [all perturbation parameters and 4 × 4 matrices](protocol/perturbations.json).

The bounds are measured extrema of the 30 individual TLS and ULS files. The original clipping operations were unavailable. Some extents exceed 30 m, including SP02_1 TLS at 35 × 35 m. Clipping a public scan to the observed bounds alone cannot guarantee the same points or order. Use the supplied samples for exact replay.

Registration uses up to 500,000 points per sensor with seeds 42 and 43. Evaluation uses up to 200,000 TLS points with seed 0. Indices are sorted and sampled without replacement. Every unit uses the same ten perturbation parameter sets. Trial 1 is fixed. The remaining nine use Python Random(2026) with absolute yaw of at least 15° or horizontal translation of at least 2 m. For rotation `R = Rz Ry Rx`, displacement `d` and original full TLS centroid `c`, the translation column is `c + d - R ` c`. The reference transform is the inverse perturbation. Each registration subprocess receives point coordinates and configuration only.

### Optional sampling checks

```powershell
python check_sampling.py S03 PATH_TO_FORESTREG_PARENT
python check_sampling.py BR03_1 PATH_TO_ORIGINAL_CROP
```

These commands compare external files against the packaged inputs. The first expects `S03/TLS_norm.las` and `S03/ULS_norm.las` under the specified parent. The second expects `TLS_1.ply` and `ULS_1.ply` inside the original crop folder.

## Training

```powershell
python training/prepare.py
python training/train.py
```

Both commands use the six S08 TLS/ULS regions in `training/`. The reference maps labeled TLS coordinates back to their native frame. Raw labels 0, 1, 2 and 3 denote ignored, stem, ground and other points. Four random offsets per region use seed 42 and a 0.35 m voxel grid. A nonzero winning class must have at least 60% of all votes. The [region counts](training/labels.csv) precede voting. The rebuild checks all five tensors against `training/training.npz`, containing 608 stem, 2,978 ground and 9,850 other centers.

`training/train.py` defines the two neighborhood encoders and classification head. It runs Adam at 0.001 for 35 epochs with inverse-frequency sampling, replacement, a maximum batch size of 128 and seed 42. New checkpoints go to `runs/training/`. Main registration always loads the supplied `models/frontend.npz`. Its SHA-256 is `727d3ebb777e3dd46924a71fc8b2c384ba67a28291b3a91baabf3253abc367fd`.

## Registration and evaluation

```powershell
python run.py forestreg --out runs/full
python run.py weiser --out runs/full
python run.py weiser --case BR03_1 --out runs/one_crop
```

[Main settings](protocol/config.json) list the settings for the paper pipeline. `src/register.py` calls `src/pipeline.py` with seed 42 and variant `A0_FULL`. The pipeline uses the ULS XY mean for centering, 0.35 m voxels and a cap of 180,000 points per side. `src/frontend.py`, `src/lfa.py` and `src/terrain.py` implement inference, neighborhood queries, height above ground and spatial selection. MapCorr receives 2,000 points per side, initially divided equally between stem and ground with a 3 m grid. Raster accumulation uses predicted-score weights. FOCS includes pilot refinement on retained structures. The function `multiscale_gicp` calls the standard Open3D GICP estimator at 0.60, 0.30 and 0.15 m on preclassification voxels. The refinement sampling cap already covers these voxels. The configuration label suw_gicp identifies this archived multiscale run. The release omits inactive experimental switches and the auxiliary raw-overlap diagnostic. That diagnostic was excluded from pose ranking. Timing of this release excludes the diagnostic and should not be substituted for the original measurements.

RE measures the rotation angle of the relative rotation. ForestReg TE compares translation columns. Weiser TE compares the two transformed positions of the perturbed TLS evaluation centroid. PE averages pointwise Euclidean distances under estimated and reference transforms. ForestReg PE covers all 180,000 source points in a seeded permutation. Success requires **RE < 1°, TE < 0.5 m and PE < 0.5 m** together. SR is the number of successes divided by all attempted cases, including failures. The reference main runs achieved 15/16 on ForestReg and 150/150 on Weiser. ForestReg main error means use successful registrations, while its median PE and ablation means include all 16 plots.

## ForestReg ablations

Run one comparison at a time. Omit `--plot S03` to evaluate all 16 test plots. For the main method, use `run.py forestreg`.

```powershell
python experiments/ablation.py wo_mapcorr --plot S03 --out runs/check
```

| Mode | Change |
|---|---|
| `random` | Random selection without the learned frontend |
| `csf` | CSF and geometric selection |
| `edge` | Frozen EdgeConv selection |
| `wo_mapcorr` | Identity initialization |
| `wo_focs` | Disable FOCS and its pilot refinement |
| `wo_suw_gicp` | Skip final GICP, retain the pilot |

The historical comparisons in `experiments/backend.py` use frontend outputs for final refinement when enabled. The main method uses preclassification voxels. The historical comparisons and main method therefore differ in refinement input. Avoid attributing their entire timing difference to a single component. Each mode writes metrics under its own directory.

CSF uses cloth-simulation-filter 1.1.7. In a repeat check, one S03 ULS ground flag differed from the archived mask and changed 672 of 2,000 selected positions. The cause remains unresolved. EdgeConv uses `models/edgeconv.pt` and the current Python interpreter unless `TORCH_PYTHON` specifies a separate CPU PyTorch environment. Its training used the S08 tensors, seed 42, two CPU threads, Adam at 0.001, 35 epochs and inverse-frequency sampling with replacement in batches of up to 128. The supplied checkpoint suffices for the comparison.

## ForestReg parameter sensitivity

Use the same LFA checkpoint, inputs, sampling, seeds, evaluation criteria and final refinement cap of 16 in every run. The two series share the main setting (K = 16, τ = 1 m), giving nine distinct configurations. Only one parameter changes at a time. Weiser uses the main setting.

| CLI option | Values | Held constant |
|---|---|---|
| `--k` (MapCorr top K) | 4, 8, 12, 16, 24 | τ = 1 m |
| `--tau` (FOCS distance in metres) | 0.5, 0.75, 1, 1.25, 1.5 | K = 16 |

```powershell
python run.py forestreg --out runs/study
python run.py forestreg --k 4 --out runs/study
python run.py forestreg --tau 0.5 --out runs/study
```

Substitute the remaining values from the table. Run the shared default once. To check just one plot, append `--case S03` and use a separate output root. With the example paths, the default writes `runs/study/forestreg/results.csv`. Other settings write separate files such as `runs/study/forestreg/K4_tau1.00/results.csv` and `runs/study/forestreg/K16_tau0.50/results.csv`. Existing case directories are never overwritten.

For each setting, compute SR over all 16 plots. For the sensitivity means, include every plot with its measured error, including failed registrations. Inspect any `no_estimate` row before computing means and never substitute zero for missing errors. The CSV also records distinct base candidate IDs, expanded candidate count and the number entering final GICP. Use elapsed time only to describe a new execution.
