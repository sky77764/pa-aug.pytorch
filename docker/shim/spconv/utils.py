"""Stub of ``spconv.utils`` providing only the name imported by box_np_ops."""


def rbbox_iou(*args, **kwargs):
    """Rotated-box IoU from spconv 1.x; not available in this shim."""
    raise NotImplementedError(
        "spconv.utils.rbbox_iou is not provided by the replication shim; "
        "install spconv 1.x if riou_cc() is needed (PA-AUG does not use it)."
    )
