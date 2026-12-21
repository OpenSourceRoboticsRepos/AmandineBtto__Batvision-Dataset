---
venue: IROS
year: 2023
repo: AmandineBtto__Batvision-Dataset
url: https://github.com/AmandineBtto/Batvision-Dataset
commit: 306eb09
paper: The Audio-Visual BatVision Dataset for Research on Sight and Sound
languages: Python
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, .dockerignore, docker/smoke_test.py, docker/run_bv2.sh, docker/fetch_bv.py, docker/const_baseline.py
base_image: pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
gpu_required: optional
data: "downloaded BatVision V2 subset (Attic, Salle_Chevalier, 2ndFloorLuxembourg; about 1.9 GB of the 6.6 GB BV2, camera images skipped) from the public share; BV1 (239 GB) not downloaded"
demo: "default run: data-free U-Net/metric smoke test; docker/run_bv2.sh: train the U-Net sound-only baseline on BV2 (batch 256, lr 0.002, AdamW, L1, 80 epochs) and evaluate test RMSE with test.py"
run_command: "docker build -t osrr/amandinebtto__batvision-dataset:demo . && docker run --rm --gpus all --shm-size=8g -v <data>/BatvisionV2:/data/BatvisionV2:ro -v <out>:/out osrr/amandinebtto__batvision-dataset:demo bash docker/run_bv2.sh"
result: partial
result_detail: "BV2 subset (3 of 7 locations, 584/184/153 train/val/test of 1911/625/584), paper settings (bs 256, lr 0.002, AdamW, L1, 80 epochs, 5.2 min on RTX 3080 Laptop): test RMSE 1.678 m, abs rel 2.038, log10 0.216, d1/d2/d3 0.410/0.611/0.738 vs paper (full BV2) 2.676 / 0.432 / 0.160 / 0.497/0.717/0.835; mean-depth constant on the same subset RMSE 1.828, d1 0.216; not comparable (subset), BV1 not run (239 GB)"
fixes: "test.py stats DataFrame crashes for batch_size>1 (per-batch vs per-image lists; run with batch 1); train/test need mode.experiment_name and an existing eval/<dataset>/<split> folder; hydra.run.dir fixed so test.py finds train.py checkpoints; dataset fetched over the share's public WebDAV (data.gouv mirror in maintenance); apt step dropped and pip --timeout/--retries for a slow network"
image_size: 6.5 GB
build_minutes: 12
work_minutes: 150
date: "2026-12-21"
---

## Summary

The repository releases the BatVision dataloaders and the paper's audio-only U-Net depth
baseline (binaural spectrogram to 256x256 depth). It releases no pretrained weights, so I trained
the baseline with the paper's hyperparameters. This host's network ran at only 0.1-0.2 MB/s
(full BV2 would have taken more than 10 h), so I trained on three of the seven BV2 locations and
evaluated with the repository's `test.py` on those locations' test split. BV1 is 239 GB, over this
machine's 60 GB download limit, so it was not run. The pipeline runs end to end, and the network
learns: validation RMSE fell from 2.74 to 1.61 m, and test d1 0.410 against 0.216 for a constant
mean-depth predictor. The numbers come from a subset with mostly smaller indoor scenes, so they
cannot be compared with Table II. Result: partial.

## Repository

`UNetSoundOnly/train.py` and `test.py` (Hydra configs in `UNetSoundOnly/conf`), dataloaders for BV1
and BV2 (`dataloader/`), U-Net in `models/unetbaseline_model.py` (`unet_256`, 54.4 M parameters),
metrics in `utils_criterion.py` (abs rel, RMSE, delta1-3, log10, MAE over pixels with gt > 0). No
weights, no Dockerfile, no tests.

## Steps

1. **Paper** (arXiv 2303.07257v3, Table II and Implementation Details). U-Net BV2 AO: RMSE
   2.676 m, REL 0.432, log10 0.160, d1/d2/d3 0.497/0.717/0.835. U-Net BV1 AO: RMSE 1.336 m.
   Training settings: batch 256, lr 0.002 for BV2 (0.001 for BV1), AdamW, L1. The paper gives no
   epoch count; `conf/mode/train.yaml` uses 80, which I kept. Pass criterion, written before the
   first run: test RMSE within 15 % of 2.676 m at the final epoch.
2. **Data.** The data.gouv mirror returned a maintenance page. The Mines Paris share
   (`cloud.minesparis.psl.eu/index.php/s/qurl3oySgTmT85M`) can be listed and downloaded over its
   public WebDAV endpoint (share token as user, header `X-Requested-With`); no login is needed.
   Sizes from PROPFIND: BV1 239.4 GB (52,220 instances, ZED depth npy files of about 4 MB each),
   BV2 6.65 GB (7 locations, 3,120 instances). Measured throughput was 0.1-0.9 MB/s, at times
   7 KB/s on a single file; the host was on flaky wifi. So I kept 3 complete locations: Attic
   (37/12/15), Salle_Chevalier (116/40/37) and 2ndFloorLuxembourg (431/132/101) train/val/test
   instances. That gives 584/184/153, against 1911/625/584 for the full split. `docker/fetch_bv.py`
   fetches a folder of the share in parallel and skips `camera/`, which the baseline does not use.
3. **Docker.** I used the pre-existing local base image `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`
   plus pip packages (hydra-core 1.3.2, pandas, opencv-headless, tensorboard, matplotlib,
   soundfile). The first build stalled for 15 min on `apt-get update`; I dropped the apt step
   because the soundfile wheel bundles libsndfile. The second build failed on a pip `TimeoutError`;
   I added `--timeout 120 --retries 10`.
4. **Smoke test** (default `docker run`, GPU): `[demo] device cuda, input (1, 2, 256, 256), output
   (1, 1, 256, 256), params 54408833`, metric check abs_rel 0.100 / delta1 1.000, `[demo] RESULT: PASS`.
5. **Training** (`docker/run_bv2.sh`, run detached as container `osrr_batvision_bv2` with
   `--memory=20g`). Settings: 80 epochs, batch 256 (fits in 16 GB), lr 0.002, AdamW, L1, no seed
   (train.py sets none). Each epoch took 3.9 s, about 5.2 min in total. Validation RMSE every 2 epochs (m):
   2.742 2.548 2.416 2.187 2.106 2.074 1.914 1.940 2.098 1.838 1.817 1.849 1.847 1.934 1.811 1.909
   1.785 1.794 1.751 1.823 1.824 1.800 1.947 1.998 1.617 1.684 1.772 1.657 1.662 1.628 1.664 1.631
   1.600 1.674 1.578 1.577 1.588 1.566 1.622 1.609 (`train.log`).
6. **Test.** `test.py` printed the epoch-50 metrics at batch 16, then crashed at `test.py:140`
   `pd.DataFrame(data=d)` with `ValueError: All arrays must be of the same length`. The per-image
   lists (`gt_images`, `pred_imgs`) and the per-batch lists (`rmse`, ...) differ in length unless
   `batch_size` is 1, which is the default in `conf/mode/test.yaml`. I reran with batch 1: the
   epoch-50 metrics are identical, and the stats pickles were written.
7. **Reference** (`docker/const_baseline.py`): predicting the mean training depth (1.418 m)
   everywhere, scored with the repository's own metric code on the same 153 test instances.

## Result

`test_bs1_epoch50.log` / `test_bs1_epoch80.log` (153 test instances) and `const_baseline.log`:

| BV2 test | RMSE (m) | abs rel | log10 | d1 | d2 | d3 | MAE (m) |
|---|---|---|---|---|---|---|---|
| Paper Table II, U-Net BV2 AO (all 7 locations, 584 test) | 2.676 | 0.432 | 0.160 | 0.497 | 0.717 | 0.835 | - |
| Ours, epoch 50 (3 locations, 153 test) | 1.679 | 2.274 | 0.231 | 0.390 | 0.579 | 0.723 | 1.001 |
| Ours, epoch 80 (final) | 1.678 | 2.038 | 0.216 | 0.410 | 0.611 | 0.738 | 0.962 |
| Constant mean depth 1.418 m (same subset) | 1.828 | 2.428 | 0.281 | 0.216 | 0.413 | 0.628 | 1.132 |

By the written criterion (RMSE within 15 % of 2.676 m), `run_bv2.sh` would print FAIL. That
criterion assumes the full test set and does not apply to the subset. On the subset the U-Net
beats the constant predictor on every metric (d1 0.410 vs 0.216). Its d1-d3 are 0.09-0.11 below
the paper's, and abs rel is about 5 times the paper's.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/AmandineBtto__Batvision-Dataset.git
cd AmandineBtto__Batvision-Dataset
docker build -t osrr/amandinebtto__batvision-dataset:demo .
docker run --rm osrr/amandinebtto__batvision-dataset:demo            # smoke test (CPU or --gpus all)
python3 docker/fetch_bv.py BatvisionV2 <data>                        # full BV2, 6.6 GB; or per location: BatvisionV2/Attic ...
docker run --rm --gpus all --shm-size=8g -v <data>/BatvisionV2:/data/BatvisionV2:ro \
  -v <out>:/out osrr/amandinebtto__batvision-dataset:demo bash docker/run_bv2.sh
docker run --rm -v <data>/BatvisionV2:/data/BatvisionV2:ro \
  osrr/amandinebtto__batvision-dataset:demo python3 docker/const_baseline.py /data/BatvisionV2
```

`run_bv2.sh` reads `EPOCHS`, `BS`, `LR` and `EVAL_EPOCHS` from the environment. With all 7
locations in `<data>/BatvisionV2` it reproduces the paper's full BV2 setting.

## Limitations / notes

- I used only 3 of the 7 BV2 locations; the network was too slow for more. The excluded locations
  include the large ones (outdoor cobblestone path, corridors, a large hall), which is likely why
  the subset's RMSE scale is smaller. These numbers are not directly comparable with Table II.
- BV1 was not run: 239 GB of ZED depth maps, over the 60 GB limit.
- Why is abs rel so much larger than the paper's (2.0 vs 0.43)? The repository's metric averages
  |gt - pred| / gt over pixels with gt > 0. After bilinear resizing to 256x256, gt can contain
  very small positive depths near holes, and the constant predictor gets 2.4 as well. The
  paper's evaluation may have masked differently. Not confirmed.
- train.py sets no seed and I ran a single training run. Both scripts wrap `main()` in
  `try/except Exception` (with Hydra the traceback is still printed), so `run_bv2.sh` checks for
  the checkpoint and metric lines instead of the exit code.
- A CPU-only path exists (the smoke test and `test.py` run on CPU), but training is GPU-sized.
- Checkpoints and data were deleted after the run; the logs stay in the scratch folder.
