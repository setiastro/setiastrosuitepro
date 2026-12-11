# tests/tool_layer/_legacy_mask_cases.py
"""
The masks Remove Green, Background Neutralization and White Balance were always blended with:
the document's mask clipped to [0, 1] (widgets.image_utils.extract_mask_from_document), the layer's
opacity IGNORED, integer masks NOT divided by their maximum, and (Remove Green only) a mask of
another size resized with cv2 nearest. `ops.apply_result.active_mask_array` reads masks differently,
so each of these tools must hand it its own mask. The expected arrays here are written out with the
old formula so the tests do not depend on git history.
"""
from __future__ import annotations

import numpy as np

H, W = 96, 128


def _gradient(h, w):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return (0.1 + 0.8 * xx / w * (0.5 + 0.5 * yy / h)).astype(np.float32)


# name -> (mask data, layer opacity)
CASES = {
    "opacity": (_gradient(H, W), 0.7),
    "uint8": ((_gradient(H, W) * 255.0).astype(np.uint8), 1.0),
    "half_size": (_gradient(H // 2, W // 2), 1.0),
}


def set_mask(doc, case):
    from setiastro.saspro.masks_core import MaskLayer
    data, opacity = CASES[case]
    doc.masks["m1"] = MaskLayer(id="m1", name=case, data=data, opacity=opacity)
    doc.active_mask_id = "m1"


def old_mask(case, resize):
    """The mask the old reader gave, HxW float32."""
    import cv2
    data, _opacity = CASES[case]
    m = np.clip(np.asarray(data).astype(np.float32), 0.0, 1.0)
    if resize and m.shape != (H, W):
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
    return m


def old_blend(src, out, case, resize=False):
    m = old_mask(case, resize)[..., None]
    return (src * (1.0 - m) + out * m).astype(np.float32)
