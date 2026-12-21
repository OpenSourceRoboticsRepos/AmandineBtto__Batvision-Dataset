"""Data-free check of the BatVision U-Net baseline: builds the paper's network,
pushes a synthetic binaural echo through the BV2 spectrogram pipeline and the
repository's depth metrics. Prints [demo] RESULT: PASS|FAIL."""
import os
import sys

import numpy as np
import torch
from hydra import compose, initialize_config_dir

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "UNetSoundOnly")
sys.path.insert(0, SRC)

from dataloader.BatvisionV2_Dataset import BatvisionV2Dataset  # noqa: E402
from dataloader.utils_dataset import get_transform  # noqa: E402
from models.unetbaseline_model import define_G  # noqa: E402
from utils_criterion import compute_errors  # noqa: E402


def main():
    with initialize_config_dir(config_dir=os.path.abspath(os.path.join(SRC, "conf")), version_base=None):
        cfg = compose(config_name="config", overrides=["dataset=batvisionv2", "mode=test"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sr = 44100
    t = np.arange(int(0.45 * sr)) / sr
    chirp = np.sin(2 * np.pi * (20 + (20000 - 20) / 0.003 * t / 2) * t) * (t < 0.003)
    echo = np.roll(chirp, int(2 * 3.0 / 340 * sr)) * 0.3
    wave = torch.tensor(np.stack([chirp + echo, chirp + 0.8 * echo]), dtype=torch.float32)
    cut = int((2 * cfg.dataset.max_depth / 340) * sr)
    ds = BatvisionV2Dataset.__new__(BatvisionV2Dataset)
    spec = ds._get_spectrogram(wave[:, :cut], n_fft=512, power=1.0, win_length=64, hop_length=16)
    spec = get_transform(cfg, convert=False)(spec).unsqueeze(0).to(device)
    model = define_G(cfg, input_nc=2, output_nc=1, ngf=64, netG="unet_256", norm="batch",
                     use_dropout=False, init_type="normal", init_gain=0.02, gpu_ids=[device])
    model.eval()
    with torch.no_grad():
        pred = model(spec)
    n_params = sum(p.numel() for p in model.parameters())
    gt = np.full((1, 256, 256), 3.0, dtype=np.float32)
    errs = compute_errors(gt, gt * 1.1)
    print(f"[demo] device {device}, input {tuple(spec.shape)}, output {tuple(pred.shape)}, params {n_params}")
    print(f"[demo] metric check on pred = 1.1 * gt: abs_rel {errs[0]:.3f}, rmse {errs[1]:.3f}, delta1 {errs[2]:.3f}")
    ok = tuple(pred.shape) == (1, 1, 256, 256) and abs(errs[0] - 0.1) < 1e-4 and errs[2] == 1.0
    print("[demo] RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
