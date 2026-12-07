# Learned Single-Image Super-Resolution with Realistic Degradation (APS360)

EDSR-lite (8 residual blocks, 64 channels, no batch norm, PixelShuffle) for 2x super-resolution,
plus a degradation-aware variant whose estimator branch predicts blur / noise / JPEG levels from
the LR input and scales the channels of every residual block.

## Quick start (Google Colab, GPU runtime)

Open `run_colab.ipynb` in Colab and run the cells top to bottom. Or, by hand:

```bash
pip install -r requirements.txt
# data
wget -q http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip -P data && unzip -q data/DIV2K_train_HR.zip -d data
wget -q http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip -P data && unzip -q data/DIV2K_valid_HR.zip -d data
mkdir -p data/benchmark && cd data/benchmark
wget -q https://huggingface.co/datasets/eugenesiow/Set5/resolve/main/data/Set5_HR.tar.gz && tar -xzf Set5_HR.tar.gz && mv Set5_HR Set5
wget -q https://huggingface.co/datasets/eugenesiow/Set14/resolve/main/data/Set14_HR.tar.gz && tar -xzf Set14_HR.tar.gz && mv Set14_HR Set14
wget -q https://huggingface.co/datasets/eugenesiow/BSD100/resolve/main/data/BSD100_HR.tar.gz && tar -xzf BSD100_HR.tar.gz && mv BSD100_HR B100
cd ../..
python prepare_data.py --src data/DIV2K_train_HR --dst data/div2k_train_npy
python prepare_data.py --src data/DIV2K_valid_HR --dst data/div2k_valid_npy

python smoke_test.py                                   # 1-minute end-to-end check
python check_data.py --train data/DIV2K_train_HR data/DIV2K_valid_HR \
       --bench data/benchmark/Set5 data/benchmark/Set14 data/benchmark/B100
python make_testsets.py --bench_root data/benchmark --sets Set5 Set14 B100   # ONCE
python evaluate.py --methods bicubic                    # bicubic baseline table
python count_params.py

python train.py --name clean    --model edsr --iters 30000 --resume
python train.py --name degraded --model edsr --degraded --iters 30000 --resume
python evaluate.py --methods bicubic runs/clean/best.pt runs/degraded/best.pt
python plot_curves.py runs/clean runs/degraded
python visualize.py --set Set14 --image comic.png --condition clean --methods bicubic runs/clean/best.pt runs/degraded/best.pt
```

Benchmark folders may be laid out as `Set5/HR/*.png` or `Set5/*.png`; both work.

## Final experiments

`run_final.ipynb` runs everything for the final report and can be re-run after any disconnect: `setup.py` only builds missing data, `run_all.py` skips finished runs, resumes unfinished ones and backs up `runs/` after each, and `evaluate.py --skip_existing` reuses earlier scores.

* `--clean_frac 0.33` with `--degraded`: one third of training samples stay clean, so degradation-aware models also learn when *not* to sharpen.
* Runs: `degaware_mix`, `edsr_mix` (same mixing, no estimator), `edsr9_mix` (parameter-matched control), `oracle_mix` (true degradation instead of the estimate), `srcnn`, and clean-data ablations `abl_*` (10k iterations).
* `make_heatmap.py`: PSNR gain over bicubic for each blur x noise condition, one panel per model.

## Final results (2x, PSNR in dB, Y channel)

| Model | Training | Set5 | Set14 | BSD100 | Set5 degraded | Set14 degraded | BSD100 degraded |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bicubic | - | 33.68 | 30.33 | 29.56 | 29.35 | 27.11 | 26.78 |
| SRCNN | clean | 36.29 | 32.24 | 31.12 | 29.51 | 27.37 | 26.92 |
| EDSR-lite | clean | 37.57 | 33.11 | 31.88 | 29.32 | 27.25 | 26.85 |
| EDSR-lite | mixed | 36.92 | 32.51 | 31.42 | 30.86 | 28.41 | 27.67 |
| EDSR-lite, 9 blocks | mixed | 37.02 | 32.61 | 31.45 | 30.97 | 28.45 | 27.71 |
| **Degradation-aware (final)** | mixed | 36.95 | 32.53 | 31.44 | 30.92 | 28.45 | 27.72 |
| Oracle (true degradation) | mixed | 37.26 | 32.86 | 31.66 | 31.74 | 28.96 | 28.03 |

"Mixed" = one third clean training samples. "Degraded" = mean over the fixed 3x3 blur/noise grid (JPEG 75).

**New data:** 8 of my own phone photos (`phone_eval.py`), downscaled by 2 and super-resolved, mean PSNR vs. the original:
bicubic 35.78, SRCNN 37.49, EDSR-lite (mixed) 37.51, final model 37.44.

## Reproducing the final experiments

Open `run_final.ipynb` in Colab (T4 GPU) and run it top to bottom; re-run after any disconnect.

* `setup.py` - downloads data and builds the fixed test sets (skips anything already there)
* `run_all.py` - trains every experiment in order (`--status` shows progress), resumes unfinished runs, backs up after each; `--report` evaluates and makes figures
* `phone_eval.py` - PSNR/SSIM on your own photos (photos with people or licence plates excluded)

## Data pipeline

* Training: DIV2K 800 HR images (validation: first 10 DIV2K-valid images, 480x480 center crop).
* Each sample: random 96x96 HR crop -> random flip / 90-degree rotation -> (optional degradation) -> 48x48 LR.
* One epoch = 16,000 patches (1,000 iterations at batch 16).
* LR generation uses a MATLAB-compatible bicubic `imresize` (`imresize.py`) so numbers match the literature.
* Realistic degradation (training): Gaussian blur sigma ~ U(0.2, 2.0) on HR (21x21 kernel) -> bicubic x1/2 ->
  Gaussian noise sigma ~ U(0, 10) (0-255 scale) -> JPEG quality ~ U{40..95}.
* Metrics: PSNR / SSIM on Y (BT.601), `scale` pixels cropped from each border.

## Fixed degraded test set

`make_testsets.py` applies a 3x3 grid (blur sigma {0.5, 1.0, 2.0} x noise sigma {0, 5, 10}, JPEG q = 75)
to every Set5 / Set14 / B100 image, with seed 0 and a per-(image, condition) noise seed. The parameters
of every file are in `testsets/degraded_params.csv`, and `testsets/MANIFEST.txt` stores a SHA-256 of
the whole folder. The same files are used for every experiment; the script refuses to overwrite them.

## Models (`models.py`)

| Model | Flag | Notes |
| --- | --- | --- |
| EDSR-lite | `--model edsr` | 8 ResBlocks, global skip, PixelShuffle x2 |
| Plain stack | `--model plain` | ablation (a): same convolutions, no skip connections |
| DegAware-EDSR | `--model degaware` | estimator LR -> d_hat in [0,1]^3; each block: x + s(d_hat) * body(x) |
| Oracle | `--model oracle` | true degradation params instead of d_hat (upper bound) |
| SRCNN | `--model srcnn` | 9-1-5 baseline on bicubic-upsampled input |

DegAware loss: L1(SR, HR) + 0.1 * MSE(d_hat, d).

## Data sources and licenses

* DIV2K: https://data.vision.ee.ethz.ch/cvl/DIV2K/ (academic research use)
* Set5, Set14, B100: standard SR benchmarks (HR images via https://huggingface.co/datasets/eugenesiow), cited in the report.

## Results so far (2x)

| Method | Set5 | Set14 | B100 | Set5 degraded | Set14 degraded | B100 degraded |
| --- | --- | --- | --- | --- | --- | --- |
| Bicubic | 33.68 / 0.9305 | 30.33 / 0.8700 | 29.56 / 0.8436 | 29.35 / 0.8178 | 27.11 / 0.7337 | 26.78 / 0.6975 |

Degraded test set: 1,071 LR images, sha256 `48b3472d23004142e244a42fa0ec4d969a90033472893b9ea986378d1a0a003a`.
EDSR-lite (8 blocks): 779,011 parameters; DegAware-EDSR: 847,334.
