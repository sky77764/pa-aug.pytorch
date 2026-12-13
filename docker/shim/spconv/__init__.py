"""Minimal stand-in for the ``spconv`` package (replication shim).

``box_np_ops.py`` imports ``spconv.utils.rbbox_iou`` at module level, but the
part-aware augmentation never calls it (it is only used by ``riou_cc``, a
rotated-IoU helper for detector post-processing). spconv 1.x needs a CUDA build
of a C++ extension, so this shim lets ``box_np_ops`` import on a CPU-only image.
"""
