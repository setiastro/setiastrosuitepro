"""Qt-free helpers for Star Stretch."""
from __future__ import annotations


def _describe_star_stretch(amount: float, sat: float, scnr: bool, is_rgb: bool,
                           mask_name: str | None = None) -> None:
    """Process-console lines for one Apply (never called from a preview)."""
    try:
        from setiastro.saspro.process_console import detail
        a = float(amount)
        f = 3.0 ** a
        lines = [f"x' = clamp(f·x / ((f − 1)·x + 1), 0, 1),   f = 3^a = 3^{a:.2f} = {f:.5g}",
                 f"slope at black {f:.5g}×,   x = {1.0 / (f + 1.0):.5f} → 0.5"
                 + ("" if is_rgb else "   (mono)")]
        if is_rgb and abs(float(sat) - 1.0) > 1e-6:
            lines.append(f"colour boost: C' = μ + {float(sat):.2f}·(C − μ),   μ = (R + G + B)/3")
        if is_rgb and scnr:
            lines.append("SCNR, average neutral: G' = min(G, (R + B)/2)")
        if mask_name:
            lines.append(f"mask '{mask_name}': out = m·x' + (1 − m)·x")
        detail(*lines)
    except Exception:
        pass
