# Batvision-Dataset (IROS 2023): U-Net sound-only depth baseline, in Docker.
#
# Build:
#   docker build -t osrr/amandinebtto__batvision-dataset:demo .
#
# Default run (no data needed, CPU or GPU): builds the paper's U-Net (unet_256),
# feeds it a synthetic binaural chirp through the BatVision V2 spectrogram
# pipeline and checks the output shape and the metric code:
#   docker run --rm osrr/amandinebtto__batvision-dataset:demo
#
# Full replication on BatVision V2 (6.6 GB, public share, see docker/fetch_bv.py):
#   python3 docker/fetch_bv.py BatvisionV2 <data>
#   docker run --rm --gpus all --shm-size=8g -v <data>/BatvisionV2:/data/BatvisionV2:ro \
#     -v <out>:/out osrr/amandinebtto__batvision-dataset:demo bash docker/run_bv2.sh
# It trains with the paper's settings (batch 256, lr 0.002, AdamW, L1, 80 epochs)
# and evaluates the test split with UNetSoundOnly/test.py; prints [demo] RESULT.
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
RUN pip install --no-cache-dir --timeout 120 --retries 10 hydra-core==1.3.2 omegaconf==2.3.0 pandas==2.2.3 \
    opencv-python-headless==4.10.0.84 tensorboard==2.18.0 matplotlib==3.9.2 soundfile==0.12.1

WORKDIR /workspace
COPY . /workspace
RUN useradd -m -u 1000 bat && chown -R bat /workspace
USER bat
CMD ["python3", "docker/smoke_test.py"]
