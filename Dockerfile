# CPU-only, headless check of Part-Aware Data Augmentation (PA-AUG, IROS 2021).
#
# The repository contains only the augmentation code (part_aware_augmentation.py,
# box_np_ops.py, geometry.py taken from second.pytorch); detectors, data loaders and
# trained weights are not part of it. This image runs the augmentation on a synthetic
# KITTI-like scene and checks each operation (dropout, swap, mix, sparse/FPS, noise,
# jitter), the paper's KITTI setting and the KITTI-D/N/S/J robustness sets.
# No training, no GPU.
#
# Build (from the repository root):
#   docker build -t osrr/sky77764__pa-aug.pytorch:demo .
# Run (prints "[demo] RESULT: PASS|FAIL", exits 0|1):
#   docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/sky77764__pa-aug.pytorch:demo
# Keep the outputs (example npz and a side-view PNG) on the host:
#   docker run --rm --cpus=3 -v "$PWD/out:/out" -e PA_AUG_OUT=/out --user "$(id -u):$(id -g)" \
#     osrr/sky77764__pa-aug.pytorch:demo
#
# Version pins: the code uses np.bool / np.int (removed in NumPy 1.24), so NumPy 1.23 and a
# matching Numba are used. box_np_ops imports spconv.utils.rbbox_iou, which PA-AUG never
# calls; docker/shim/spconv provides a stub so no CUDA build of spconv 1.x is needed.
FROM python:3.8-slim

RUN pip install --no-cache-dir numpy==1.23.5 numba==0.56.4 matplotlib==3.7.5

WORKDIR /workspace/pa-aug
COPY *.py ./
COPY docker/shim /opt/shim
COPY docker/demo /workspace/pa-aug/docker/demo

ENV PYTHONPATH=/opt/shim \
    PA_AUG_REPO=/workspace/pa-aug \
    NUMBA_CACHE_DIR=/home/demo/.cache/numba \
    MPLCONFIGDIR=/home/demo/.cache/matplotlib

RUN useradd -m -u 1000 demo
USER demo

CMD ["python3", "docker/demo/run_pa_aug_demo.py"]
