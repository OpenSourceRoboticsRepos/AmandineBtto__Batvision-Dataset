# CLAUDE.md

## What this is

Official code for "The Audio-Visual BatVision Dataset for Research on Sight and Sound"
(Brunetto, Hornauer, Yu, Moutarde, IROS 2023). The repository holds dataloaders for the
two dataset parts (BatVision V1, UC Berkeley; BatVision V2, Mines Paris) and the paper's
audio-only depth baseline: a U-Net (pix2pix-style `unet_256`, 8 down/up blocks with skip
connections) that maps a 2-channel binaural spectrogram (256x256) to a depth map (256x256).
No pretrained weights are released.

## Layout

- `UNetSoundOnly/train.py`: training (Hydra, `mode=train`), L1 loss on pixels with valid
  depth, AdamW, checkpoints every `saving_checkpoints` epochs into `./checkpoints/<exp>/`,
  TensorBoard logs into `./logs/<exp>/`. The experiment name is
  `<generator>_<dataset>_BS<bs>_Lr<lr>_<optimizer>_<experiment_name>`; `mode.experiment_name` must be set.
- `UNetSoundOnly/test.py`: evaluation (`mode=test`), loads `./checkpoints/<mode.experiment_name>/checkpoint_<N>.pth`,
  prints abs rel, RMSE, delta1-3, log10, MAE (metrics in `utils_criterion.py`), writes a pickle
  into `<stat_dir><dataset>/<split>/` (the folder must exist).
- `UNetSoundOnly/dataloader/`: `BatvisionV1Dataset` (one root with train/val/test csv; npy audio,
  ZED depth npy in mm, clipped at 12 m) and `BatvisionV2Dataset` (one folder per location, each with
  csv files; wav audio cut to the max-depth round trip, RealSense depth npy in mm, clipped at 30 m).
- `UNetSoundOnly/conf/`: Hydra configs (`dataset=batvisionv1|batvisionv2`, `mode=train|test`).
- Both scripts catch every exception and print only "Exception happened during ...": check that
  checkpoints / metric lines exist rather than relying on the exit code.

## Data

Public share (no login): https://cloud.minesparis.psl.eu/index.php/s/qurl3oySgTmT85M
(mirror: doi:10.57745/HYLZNL). BV2 is 6.6 GB (3,120 instances), BV1 is 239 GB (52,220 instances,
most of it ZED depth npy files). `docker/fetch_bv.py <folder> <dest>` downloads a folder of the
share over public WebDAV in parallel, skipping the `camera/` RGB images the baseline does not use.

## Docker

- `Dockerfile` (base `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`, adds hydra, pandas,
  soundfile, tensorboard...). Default command `docker/smoke_test.py`: data-free check of the
  network and metrics (CPU or GPU).
- `docker/run_bv2.sh`: trains on BV2 with the paper's settings (batch 256, lr 0.002, AdamW, L1,
  80 epochs as in `conf/mode/train.yaml`) and evaluates test RMSE at epochs 50 and 80 against
  Table II (U-Net BV2 AO, RMSE 2.676 m). Mount the data at `/data/BatvisionV2` and an output dir at `/out`;
  use `--gpus all --shm-size=8g`.
