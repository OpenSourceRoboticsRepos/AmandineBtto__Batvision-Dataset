"""Reference for the test metrics: predict the mean training depth everywhere.
Usage: python3 docker/const_baseline.py <BatvisionV2 root>"""
import os
import sys

import numpy as np
from hydra import compose, initialize_config_dir

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "UNetSoundOnly")
sys.path.insert(0, SRC)
from dataloader.BatvisionV2_Dataset import BatvisionV2Dataset  # noqa: E402
from utils_criterion import compute_errors  # noqa: E402

with initialize_config_dir(config_dir=os.path.abspath(os.path.join(SRC, "conf")), version_base=None):
    cfg = compose(config_name="config", overrides=["dataset=batvisionv2", f"dataset.dataset_dir={sys.argv[1]}"])
m = cfg.dataset.max_depth
train = BatvisionV2Dataset(cfg, "train.csv")
vals = [train[i][1].numpy() for i in range(len(train))]
mean = float(np.mean([v[v > 0].mean() for v in vals])) * m
test = BatvisionV2Dataset(cfg, "test.csv")
errs = np.array([compute_errors(test[i][1].numpy() * m, np.full((1, 256, 256), mean, np.float32)) for i in range(len(test))]).mean(0)
print(f"constant {mean:.3f} m on {len(test)} test: abs rel {errs[0]:.3f} RMSE {errs[1]:.3f} "
      f"d1 {errs[2]:.3f} d2 {errs[3]:.3f} d3 {errs[4]:.3f} log10 {errs[5]:.3f} MAE {errs[6]:.3f}")
