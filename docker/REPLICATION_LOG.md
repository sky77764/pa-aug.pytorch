---
venue: IROS
year: 2021
repo: sky77764__pa-aug.pytorch
url: https://github.com/sky77764/pa-aug.pytorch
commit: 45b730c
paper: Part-Aware Data Augmentation for 3D Object Detection in Point Cloud
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/demo/run_pa_aug_demo.py, docker/shim/spconv/__init__.py, docker/shim/spconv/utils.py
base_image: python:3.8-slim
gpu_required: "no"
data: synthetic (KITTI-like scene generated in the demo, 39k points, 4 Cars, 3 Pedestrians, 2 Cyclists)
demo: applies PA-AUG to a synthetic KITTI-like scene and checks partitioning, each of the five part-level operations plus jitter, the paper's KITTI setting (200 draws, regular and random partitions) and the KITTI-D/N/S/J robustness sets
run_command: docker build -t osrr/sky77764__pa-aug.pytorch:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/sky77764__pa-aug.pytorch:demo
result: partial
result_detail: "16/16 augmentation checks pass (Car 8 / Ped-Cyc 4 parts, dropout, swap, mix, sparse40 FPS, noise10, jitter std 0.0995 for 0.1, paper setting 200 draws at 10 ms/frame, KITTI-D/N/S/J); detector AP gains not checkable (needs training, no weights released)"
fixes: NumPy pinned to 1.23.5 (np.bool / np.int); stub spconv.utils.rbbox_iou on PYTHONPATH (imported by box_np_ops but unused by PA-AUG; spconv 1.x needs a CUDA build)
image_size: 401 MB
build_minutes: 1
work_minutes: 30
date: "2026-12-13"
---

## Summary

The repository is the reference implementation of PA-AUG (Choi, Song, Kwak, IROS 2021): a data augmentation for
LiDAR 3D object detection that divides each ground-truth box into parts (8 for Car, 4 for Pedestrian and Cyclist)
and applies five part-level operations (dropout, swap, mix, sparse, noise). It contains only the augmentation
(`part_aware_augmentation.py`) and two helper files from second.pytorch; there is no detector, data loader, dataset
or trained model. The paper's results (KITTI AP of detectors trained with PA-AUG, robustness on KITTI-D/N/S/J)
need training, which is out of scope, and no weights were released, so only the augmentation itself was checked.

A CPU-only Docker image runs the augmentation on a synthetic KITTI-like scene and checks the specific behaviour
of every operation, the paper's KITTI parameter string on 200 random draws (regular and random partitions) and
the generation of the four robustness test sets. All 16 checks pass. Result `partial`: the augmentation works as
described, the paper's quantitative claims cannot be checked without training.

## Repository

- `part_aware_augmentation.py` (830 lines): `PartAwareAugmentation(points, gt_boxes, gt_names, class_names,
  random_partition)`, `.augment(pa_aug_param)`, operations `dropout_partitions`, `swap_partitions(_random)`,
  `mix_partitions(_random)`, `make_points_sparse` (FPS), `jittering`, `generate_random_noise(_random)`,
  `create_robusteness_test_data` (KITTI-D/N/S/J).
- `box_np_ops.py`, `geometry.py`: Numba box utilities from second.pytorch.
- README: usage snippet and the paper's KITTI string `dropout_p02_swap_p02_mix_p02_sparse40_p01_noise10_p01`;
  points to sky77764/PA-AUG-MD3D for the OpenPCDet integration.
- No Dockerfile, no requirements file, no tests, no data.

## Steps

1. Read the README and the three Python files. Imports: numpy, numba, and `from spconv.utils import rbbox_iou` in
   `box_np_ops.py`. `rbbox_iou` is used only by `riou_cc` (rotated IoU), which the augmentation never calls; the
   functions PA-AUG uses are `points_corners_in_rbbox`, `points_in_corners`, `center_to_corner_box3d`,
   `corners_nd`, `rotation_3d_in_axis`. The code uses `np.bool` and `np.int`, removed in NumPy 1.24. Boxes use
   the gravity-centre convention (origin 0.5, 0.5, 0.5), i.e. OpenPCDet lidar boxes.
2. Data: looked for a small KITTI frame with labels on this machine; only an 800-point mmdetection3d test scan
   with one Pedestrian was found, which cannot exercise swap/mix (need two boxes of the same class). A synthetic
   scene is generated instead: ground points to 40 m plus the sensor-facing faces of 4 Cars, 3 Pedestrians and
   2 Cyclists, with density decreasing as 1/range^2 (172 to 2807 points per box, 39,349 points in total).
3. `Dockerfile`: `python:3.8-slim`, numpy 1.23.5, numba 0.56.4, matplotlib 3.7.5; `docker/shim/spconv` (stub of
   `spconv.utils.rbbox_iou` that raises NotImplementedError if called) on `PYTHONPATH`; non-root user `demo`.
   First build: about 1 minute, no errors.
4. `docker/demo/run_pa_aug_demo.py`: 16 checks (see Result). Each operation is run on its own with p=1 and its
   specific effect is verified: dropout empties exactly one part per box and the point count drops by its size;
   dropout4 empties all 4 parts of Pedestrians/Cyclists and these boxes are masked out of `gt_boxes_mask`; swap
   replaces a part by as many points as the same part of another same-class box and they lie inside the
   destination part; mix adds them; sparse cuts every part with more than 40 points to exactly 40 points, a subset
   of the originals; noise adds 10 points inside every part; jitter keeps counts and has the requested sigma.
   First run: 16/16 PASS. Then moved Numba/Matplotlib caches from `/tmp` to the user's home, renamed the figure,
   rebuilt and reran (same result), and tested writing outputs to a mounted folder with `--user`.
5. All containers ran with `--cpus=3` and `-e NVIDIA_VISIBLE_DEVICES=void` (no GPU).

## Result

```
[demo] scene: 39349 points, 9 boxes (4xCar, 3xPedestrian, 2xCyclist), points per box [2807, 1824, 526, 172, 1850, 605, 328, 1032, 208]
[demo] PASS  parse paper param string               {'dropout': 1, 'dropout_p': 0.2, 'swap': 1, 'swap_p': 0.2, 'mix': 1, 'mix_p': 0.2, 'sparse': 40, 'sparse_p': 0.1, 'noise': 10, 'noise_p': 0.1, 'jitter': 0, 'random': False}
[demo] PASS  partition: fg+bg == all points         fg 9352 + bg 29997 = 39349 (input 39349)
[demo] PASS  partition: Car 8 octants, Ped/Cyc 4 quads non-empty partitions per box [7, 7, 6, 6, 4, 4, 4, 4, 4]
[demo] PASS  dropout1: one partition emptied per box removed 910 points, 39349 -> 38439
[demo] PASS  dropout4: empty Ped/Cyc boxes masked out gt_boxes_mask [1, 1, 1, 1, 0, 0, 0, 0, 0]
[demo] PASS  swap: same part taken from same-class box 9 partitions swapped, all inside the destination part
[demo] PASS  mix: own + same-class part points      9 partitions mixed, all inside the destination part
[demo] PASS  sparse40 (FPS): dense parts cut to 40  38 partitions > 40 pts reduced to 40 (subset of originals)
[demo] PASS  noise10: +10 random pts inside each part 52 partitions x 10 points
[demo] PASS  jitter0.1: same count, xyz noise std ~0.1 std 0.0995 over 9352 points (intensity also jittered, std 0.1007)
[demo] PASS  paper config                           200 draws, 10 ms/frame, points 36735-41097 (input 39349), boxes kept 9-9; draws using dropout/swap/mix/sparse/jitter/noise: 179/173/173/197/0/197
[demo] PASS  paper config (random partition)        200 draws, 13 ms/frame, points 38107-43326 (input 39349), boxes kept 9-9; draws using dropout/swap/mix/sparse/jitter/noise: 165/69/71/61/0/199
[demo] PASS  robustness set KITTI-D                 drop largest part per box: 39349 -> 36570 points
[demo] PASS  robustness set KITTI-N                 20% points -> noise: 39349 -> 39349 points
[demo] PASS  robustness set KITTI-S                 FPS to 30%: 39349 -> 11804 points
[demo] PASS  robustness set KITTI-J                 jitter sigma 0.1: 39349 -> 39349 points
[demo] outputs written to /tmp/pa_aug_2llnrqqa
[demo] 16/16 checks passed
[demo] RESULT: PASS
```

The run takes about 15 s with `--cpus=3` (most of it Numba compilation). The side-view figure
(`pa_aug_side_view.png`) shows one Car, Pedestrian and Cyclist before and after all operations with p=1: parts
dropped, swapped parts, sparse parts and the uniform noise points are visible.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/sky77764__pa-aug.pytorch.git
cd sky77764__pa-aug.pytorch
docker build -t osrr/sky77764__pa-aug.pytorch:demo .
docker run --rm --cpus=3 osrr/sky77764__pa-aug.pytorch:demo
# keep the example npz and figure:
mkdir -p out && docker run --rm --cpus=3 -v "$PWD/out:/out" -e PA_AUG_OUT=/out \
  --user "$(id -u):$(id -g)" osrr/sky77764__pa-aug.pytorch:demo
```

On a host whose default Docker runtime is `nvidia`, add `-e NVIDIA_VISIBLE_DEVICES=void`; no GPU is used.

## Limitations / notes

- Only the augmentation was checked. The paper's claims (AP gains of PointPillars/SECOND/PV-RCNN etc. trained with
  PA-AUG on KITTI, robustness on KITTI-D/N/S/J) need training detectors, which is out of scope; no trained weights
  are released in this repository.
- The input scene is synthetic (box faces plus ground), not a real KITTI frame. The checks are about the geometry
  and bookkeeping of the operations, which do not depend on how the points were captured.
- Upstream quirks seen while reading the code (not changed): `interpret_pa_aug_param` reads `param_list[i + 1]`
  after every operation token, so a string ending in an operation without a `pXX` suffix raises IndexError;
  `jittering` also adds noise to the intensity column; `get_partition_corners` calls `exit()` on a bad index.
- In the paper string "jitter" is absent, so jitter is never applied by `augment` with the KITTI setting (0 draws
  in the output above), consistent with the paper's five operations.
