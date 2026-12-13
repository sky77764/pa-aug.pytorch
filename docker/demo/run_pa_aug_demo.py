#!/usr/bin/env python3
"""Headless check of Part-Aware Data Augmentation (PA-AUG, IROS 2021).

The repository ships only the augmentation (part_aware_augmentation.py plus the
box helpers from second.pytorch). No detector, no weights and no data loader
are included, so this demo checks the augmentation itself, without training:

  1. builds a synthetic LiDAR-like KITTI scene (ground plane plus the visible
     faces of 4 Cars, 3 Pedestrians and 2 Cyclists, density ~ 1/range^2) with
     ground-truth boxes in the OpenPCDet lidar format [x, y, z, dx, dy, dz, yaw];
  2. checks the partitioning (Car 8 octants, Pedestrian/Cyclist 4 quadrants);
  3. applies each of the five operations of the paper with p=1 and checks its
     specific behaviour (dropout, swap, mix, sparse (FPS), noise) plus jitter;
  4. runs the paper's KITTI setting
     "dropout_p02_swap_p02_mix_p02_sparse40_p01_noise10_p01" and the
     random-partition variant on many random draws;
  5. builds the KITTI-D/N/S/J robustness test sets of the paper.

Prints one line per check and a final "[demo] RESULT: PASS|FAIL".
Outputs (npz point clouds and a side-view figure of one object per class) go to $PA_AUG_OUT or a temp dir.
"""
import os
import sys
import tempfile
import time

import numpy as np

REPO = os.environ.get(
    "PA_AUG_REPO", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, REPO)

import box_np_ops  # noqa: E402  (repository module, path set above)
from part_aware_augmentation import PartAwareAugmentation  # noqa: E402

CLASS_NAMES = ["Car", "Pedestrian", "Cyclist"]
PAPER_PARAM = "dropout_p02_swap_p02_mix_p02_sparse40_p01_noise10_p01"
NUM_PART = {"Car": 8, "Pedestrian": 4, "Cyclist": 4}
SENSOR = np.array([0.0, 0.0, 0.0])
GROUND_Z = -1.73

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print("[demo] {:<5} {:<38} {}".format("PASS" if ok else "FAIL", name, detail), flush=True)


# --------------------------------------------------------------------------- #
# synthetic scene                                                              #
# --------------------------------------------------------------------------- #
def to_world(local, box):
    pts = box_np_ops.rotation_3d_in_axis(local[None, :, :3], np.array([box[6]]), axis=2)[0]
    return pts + box[:3]


def to_local(points, box):
    pts = points[:, :3] - box[:3]
    return box_np_ops.rotation_3d_in_axis(pts[None], np.array([-box[6]]), axis=2)[0]


def sample_object(box, rng, density=60000.0):
    """Points on the faces of `box` that face the sensor (slightly inside)."""
    half = box[3:6] / 2.0
    dist = np.linalg.norm(box[:3] - SENSOR)
    pts = []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            normal = np.zeros(3)
            normal[axis] = sign
            face_c = normal * half
            n_w = to_world(normal[None], np.r_[0, 0, 0, box[3:7]])[0]
            c_w = to_world(face_c[None], box)[0]
            if np.dot(n_w, SENSOR - c_w) <= 0:
                continue
            other = [a for a in range(3) if a != axis]
            area = box[3 + other[0]] * box[3 + other[1]]
            n = int(min(4000, density * area / dist ** 2 * abs(np.dot(n_w, (SENSOR - c_w) / np.linalg.norm(SENSOR - c_w)))))
            if n <= 0:
                continue
            loc = np.zeros((n, 3))
            loc[:, axis] = sign * half[axis] * 0.97
            for a in other:
                loc[:, a] = rng.uniform(-half[a] * 0.97, half[a] * 0.97, n)
            pts.append(to_world(loc, box))
    pts = np.concatenate(pts, 0)
    inten = rng.uniform(0.0, 1.0, (pts.shape[0], 1))
    return np.hstack([pts, inten])


def make_scene(seed=0):
    rng = np.random.default_rng(seed)
    # [x, y, z(center), dx (length), dy (width), dz (height), yaw]
    specs = [
        ("Car", 8.0, -3.0, 3.9, 1.6, 1.56, 0.1),
        ("Car", 14.0, 3.5, 4.2, 1.7, 1.50, 1.5),
        ("Car", 22.0, -4.0, 3.7, 1.6, 1.45, -0.3),
        ("Car", 30.0, 6.0, 4.0, 1.65, 1.55, 2.9),
        ("Pedestrian", 7.0, 2.0, 0.8, 0.6, 1.75, 0.8),
        ("Pedestrian", 11.0, 5.0, 0.7, 0.6, 1.65, -1.2),
        ("Pedestrian", 16.0, -6.5, 0.9, 0.65, 1.80, 2.0),
        ("Cyclist", 10.0, -7.0, 1.8, 0.6, 1.75, 0.0),
        ("Cyclist", 18.0, 1.0, 1.7, 0.55, 1.70, 3.0),
    ]
    names, boxes, objs = [], [], []
    for name, x, y, dx, dy, dz, yaw in specs:
        box = np.array([x, y, GROUND_Z + dz / 2.0, dx, dy, dz, yaw])
        names.append(name)
        boxes.append(box)
        objs.append(sample_object(box, rng))
    # ground: rings of decreasing density
    r = np.sqrt(rng.uniform(2.0 ** 2, 40.0 ** 2, 30000))
    th = rng.uniform(-np.pi / 4, np.pi / 4, r.size)
    ground = np.stack([r * np.cos(th), r * np.sin(th),
                       GROUND_Z - 0.05 + rng.normal(0, 0.02, r.size),
                       rng.uniform(0, 0.3, r.size)], 1)
    points = np.concatenate(objs + [ground], 0)
    return points, np.array(boxes), np.array(names)


# --------------------------------------------------------------------------- #
# helpers                                                                      #
# --------------------------------------------------------------------------- #
def new_aug(points, boxes, names, random_partition=False):
    return PartAwareAugmentation(points.copy(), boxes.copy(), names.copy(),
                                 class_names=CLASS_NAMES, random_partition=random_partition)


def counts(aug):
    return [[p.shape[0] for p in parts] for parts in aug.separated_box_points]


def sign_pattern(local):
    return np.sign(local)


def partition_region_ok(aug, i, j, pts, tol=1e-6):
    """All points of `pts` lie in partition j of box i (same corners as the code)."""
    if pts.shape[0] == 0:
        return True
    corners = aug.partition_corners[i][j:j + 1]
    inside = box_np_ops.points_in_corners(pts, corners)[:, 0]
    return bool(np.all(inside))


# --------------------------------------------------------------------------- #
# checks                                                                       #
# --------------------------------------------------------------------------- #
def main():
    out_dir = os.environ.get("PA_AUG_OUT") or tempfile.mkdtemp(prefix="pa_aug_")
    os.makedirs(out_dir, exist_ok=True)
    points, boxes, names = make_scene(0)
    n_total = points.shape[0]
    in_box = box_np_ops.points_corners_in_rbbox(points, boxes)[0]
    per_box = in_box.sum(0)
    print("[demo] scene: {} points, {} boxes ({}), points per box {}".format(
        n_total, len(boxes), ", ".join("{}x{}".format(int((names == c).sum()), c) for c in CLASS_NAMES),
        per_box.tolist()))

    # 1. parameter parsing --------------------------------------------------
    aug = new_aug(points, boxes, names)
    d = aug.interpret_pa_aug_param(PAPER_PARAM)
    exp = {"dropout": 1, "dropout_p": 0.2, "swap": 1, "swap_p": 0.2, "mix": 1, "mix_p": 0.2,
           "sparse": 40, "sparse_p": 0.1, "noise": 10, "noise_p": 0.1, "jitter": 0, "random": False}
    check("parse paper param string", all(d[k] == v for k, v in exp.items()),
          "{}".format({k: d[k] for k in exp}))

    # 2. partitioning -------------------------------------------------------
    c = counts(aug)
    n_fg = sum(sum(x) for x in c)
    ok_count = all(sum(c[i]) == per_box[i] for i in range(len(boxes)))
    check("partition: fg+bg == all points", n_fg + aug.bg_points.shape[0] == n_total and ok_count,
          "fg {} + bg {} = {} (input {})".format(n_fg, aug.bg_points.shape[0], n_fg + aug.bg_points.shape[0], n_total))
    ok_parts = True
    for i in range(len(boxes)):
        k = NUM_PART[names[i]]
        pats = set()
        for j in range(k):
            pts = aug.separated_box_points[i][j]
            if pts.shape[0] == 0:
                continue
            s = sign_pattern(to_local(pts, boxes[i]))
            const = [a for a in range(3) if np.all(s[:, a] == s[0, a])]
            # Car: octants (3 split axes), Ped/Cyclist: quadrants (2 split axes)
            need = 3 if names[i] == "Car" else 2
            if len(const) < need:
                ok_parts = False
            pats.add(tuple(s[0, const]))
        nonempty = sum(1 for j in range(k) if aug.separated_box_points[i][j].shape[0] > 0)
        if len(pats) != nonempty:
            ok_parts = False
    check("partition: Car 8 octants, Ped/Cyc 4 quads", ok_parts,
          "non-empty partitions per box {}".format([sum(1 for x in ci if x) for ci in c]))

    # 3a. dropout -----------------------------------------------------------
    np.random.seed(1)
    aug = new_aug(points, boxes, names)
    before = counts(aug)
    aug.dropout_partitions(num_dropout_partition=1, p=1.0)
    after = counts(aug)
    ok = True
    removed = 0
    for i in range(len(boxes)):
        dropped = [j for j in range(len(before[i])) if aug.aug_flag[i, j, 0]]
        removed += sum(before[i][j] for j in dropped)
        ok &= len(dropped) == 1 and all(after[i][j] == 0 for j in dropped)
        ok &= all(after[i][j] == before[i][j] for j in range(len(before[i])) if j not in dropped)
    pts_after = np.vstack((aug.stack_fg_points(), aug.bg_points))
    check("dropout1: one partition emptied per box", ok and pts_after.shape[0] == n_total - removed,
          "removed {} points, {} -> {}".format(removed, n_total, pts_after.shape[0]))
    np.random.seed(2)
    aug = new_aug(points, boxes, names)
    aug.dropout_partitions(num_dropout_partition=4, p=1.0)
    mask = np.array(aug.gt_boxes_mask)
    exp_mask = names == "Car"
    check("dropout4: empty Ped/Cyc boxes masked out", np.array_equal(mask, exp_mask),
          "gt_boxes_mask {}".format(mask.astype(int).tolist()))

    # 3b. swap ---------------------------------------------------------------
    np.random.seed(3)
    aug = new_aug(points, boxes, names)
    before = counts(aug)
    aug.swap_partitions(num_swap=1, p=1.0)
    after = counts(aug)
    ok, nswap = True, 0
    for i in range(len(boxes)):
        for j in range(len(before[i])):
            if not aug.aug_flag[i, j, 1]:
                ok &= after[i][j] == before[i][j]
                continue
            nswap += 1
            same = [t for t in range(len(boxes)) if t != i and names[t] == names[i]]
            ok &= after[i][j] in [before[t][j] for t in same]
            ok &= partition_region_ok(aug, i, j, aug.separated_box_points[i][j])
    check("swap: same part taken from same-class box", ok and nswap == len(boxes),
          "{} partitions swapped, all inside the destination part".format(nswap))

    # 3c. mix ----------------------------------------------------------------
    np.random.seed(4)
    aug = new_aug(points, boxes, names)
    before = counts(aug)
    aug.mix_partitions(num_mix=1, p=1.0)
    after = counts(aug)
    ok, nmix = True, 0
    for i in range(len(boxes)):
        for j in range(len(before[i])):
            if not aug.aug_flag[i, j, 2]:
                ok &= after[i][j] == before[i][j]
                continue
            nmix += 1
            same = [t for t in range(len(boxes)) if t != i and names[t] == names[i]]
            ok &= (after[i][j] - before[i][j]) in [before[t][j] for t in same]
            ok &= partition_region_ok(aug, i, j, aug.separated_box_points[i][j])
    check("mix: own + same-class part points", ok and nmix == len(boxes),
          "{} partitions mixed, all inside the destination part".format(nmix))

    # 3d. sparse (farthest point sampling) ----------------------------------
    np.random.seed(5)
    aug = new_aug(points, boxes, names)
    before = counts(aug)
    orig = [[p.copy() for p in parts] for parts in aug.separated_box_points]
    aug.make_points_sparse(num_points_limit=40, p=1.0, FPS=True)
    after = counts(aug)
    ok, nsp = True, 0
    for i in range(len(boxes)):
        for j in range(len(before[i])):
            if before[i][j] > 40:
                nsp += 1
                ok &= after[i][j] == 40
                o = {tuple(r) for r in orig[i][j]}
                ok &= all(tuple(r) in o for r in aug.separated_box_points[i][j])
            else:
                ok &= after[i][j] == before[i][j]
    check("sparse40 (FPS): dense parts cut to 40", ok,
          "{} partitions > 40 pts reduced to 40 (subset of originals)".format(nsp))

    # 3e. noise ---------------------------------------------------------------
    np.random.seed(6)
    aug = new_aug(points, boxes, names)
    before = counts(aug)
    aug.generate_random_noise(num_points=10, p=1.0)
    after = counts(aug)
    ok = True
    for i in range(len(boxes)):
        for j in range(len(before[i])):
            ok &= after[i][j] == before[i][j] + 10
            ok &= partition_region_ok(aug, i, j, aug.separated_box_points[i][j][-10:])
    check("noise10: +10 random pts inside each part", ok,
          "{} partitions x 10 points".format(sum(len(b) for b in before)))

    # 3f. jitter ------------------------------------------------------------
    np.random.seed(7)
    aug = new_aug(points, boxes, names)
    orig = [[p.copy() for p in parts] for parts in aug.separated_box_points]
    aug.jittering(sigma=0.1, p=1.0)
    deltas = np.concatenate([(aug.separated_box_points[i][j] - orig[i][j])
                             for i in range(len(boxes)) for j in range(len(orig[i]))], 0)
    std = deltas[:, :3].std()
    check("jitter0.1: same count, xyz noise std ~0.1", abs(std - 0.1) < 0.005,
          "std {:.4f} over {} points (intensity also jittered, std {:.4f})".format(
              std, deltas.shape[0], deltas[:, 3].std()))

    # 4. full paper setting, many draws ------------------------------------
    for rand in (False, True):
        param = ("random_" if rand else "") + PAPER_PARAM
        np.random.seed(100)
        sizes, kept, flags, t0, err = [], [], np.zeros(6), time.time(), None
        trials = 200
        try:
            for _ in range(trials):
                aug = new_aug(points, boxes, names, random_partition=rand)
                pts, m = aug.augment(pa_aug_param=param)
                if not np.all(np.isfinite(pts)) or pts.shape[1] != 4:
                    raise ValueError("bad output array")
                sizes.append(pts.shape[0])
                kept.append(sum(m))
                flags += aug.aug_flag.reshape(-1, 6).any(0) if aug.aug_flag.size else 0
        except Exception as exc:  # report, do not hide
            err = repr(exc)
        dt = (time.time() - t0) / max(1, len(sizes)) * 1000
        detail = err or ("{} draws, {:.0f} ms/frame, points {}-{} (input {}), boxes kept {}-{}; "
                         "draws using dropout/swap/mix/sparse/jitter/noise: {}").format(
            trials, dt, min(sizes), max(sizes), n_total, min(kept), max(kept),
            "/".join(str(int(f)) for f in flags))
        check("paper config" + (" (random partition)" if rand else ""),
              err is None and len(sizes) == trials and flags[0] > 0 and flags[1] > 0 and flags[2] > 0
              and flags[5] > 0, detail)

    # 5. robustness test sets (KITTI-D/N/S/J) -------------------------------
    for name, rule in (("KITTI-D", "drop largest part per box"), ("KITTI-N", "20% points -> noise"),
                       ("KITTI-S", "FPS to 30%"), ("KITTI-J", "jitter sigma 0.1")):
        np.random.seed(8)
        aug = new_aug(points, boxes, names)
        before = counts(aug)
        _stdout = sys.stdout
        sys.stdout = open(os.devnull, "w")  # KITTI-D prints one count per box
        try:
            pts = aug.create_robusteness_test_data(test_name=name)[0]
        finally:
            sys.stdout.close()
            sys.stdout = _stdout
        if name == "KITTI-D":
            expn = n_total - sum(max(b) for b in before)
        elif name == "KITTI-S":
            expn = int(n_total * 0.3)
        else:
            expn = n_total
        check("robustness set " + name, pts.shape[0] == expn,
              "{}: {} -> {} points".format(rule, n_total, pts.shape[0]))

    # outputs -----------------------------------------------------------------
    np.random.seed(0)
    aug = new_aug(points, boxes, names)
    aug_pts, m = aug.augment(pa_aug_param="dropout_p10_swap_p10_mix_p10_sparse40_p10_noise10_p10")
    np.savez(os.path.join(out_dir, "pa_aug_example.npz"), points=points, gt_boxes=boxes,
             gt_names=names, aug_points=aug_pts, gt_boxes_mask=np.array(m))
    try:
        save_figure(points, aug_pts, boxes, names, os.path.join(out_dir, "pa_aug_side_view.png"))
    except ImportError:
        pass
    print("[demo] outputs written to {}".format(out_dir))

    n_ok = sum(RESULTS)
    print("[demo] {}/{} checks passed".format(n_ok, len(RESULTS)))
    print("[demo] RESULT: {}".format("PASS" if n_ok == len(RESULTS) else "FAIL"))
    return 0 if n_ok == len(RESULTS) else 1


def save_figure(points, aug_pts, boxes, names, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    corners = box_np_ops.center_to_corner_box3d(boxes[:, :3], boxes[:, 3:6], boxes[:, 6])
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for row, (pts, title) in enumerate(((points, "original"), (aug_pts, "PA-AUG (all ops, p=1)"))):
        for col, k in enumerate((0, 4, 7)):  # one Car, one Pedestrian, one Cyclist
            ax = axes[row, col]
            c = corners[k]
            sel = box_np_ops.points_in_corners(pts, c[None])[:, 0]
            loc = to_local(pts[sel], boxes[k])
            ax.scatter(loc[:, 0], loc[:, 2], s=2)
            ax.set_title("{} #{} {} ({} pts), side view".format(names[k], k, title, sel.sum()))
            ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
