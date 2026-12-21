"""Deterministic object placement in local scene coordinates (metres)."""

import numpy as np


def layout_bounds(cfg):
    cube_lo = np.asarray(cfg["cube"]["xy_min"], dtype=float)
    cube_hi = np.asarray(cfg["cube"]["xy_max"], dtype=float)
    target = cfg["target"]
    target_lo = np.asarray(target.get("xy_min", target["center_xy"]), dtype=float)
    target_hi = np.asarray(target.get("xy_max", target["center_xy"]), dtype=float)
    for lo, hi in ((cube_lo, cube_hi), (target_lo, target_hi)):
        if (lo.shape != (2,) or hi.shape != (2,)
                or not np.isfinite(np.r_[lo, hi]).all() or np.any(lo > hi)):
            raise ValueError("Object sampling bounds must be finite XY pairs with min <= max.")
    if ("xy_min" in target) != ("xy_max" in target):
        raise ValueError("Target sampling requires both xy_min and xy_max.")
    margin = float(target.get("spawn_clearance_m", 0.01))
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("Target spawn clearance must be finite and nonnegative.")
    table_xy = np.asarray(cfg["table"]["center"][:2])
    table_half = np.asarray(cfg["table"]["size"][:2]) / 2
    probability = float(cfg.get("layout", {}).get("swap_probability", 0.0))
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("layout.swap_probability must be in [0, 1].")
    bounds = [
        (cube_lo, cube_hi, cfg["cube"]["size"] / 2),
        (target_lo, target_hi, np.asarray(target["size"]) / 2),
    ]
    if probability > 0:
        bounds.extend([
            (target_lo, target_hi, cfg["cube"]["size"] / 2),
            (cube_lo, cube_hi, np.asarray(target["size"]) / 2),
        ])
    for lo, hi, half in bounds:
        if np.any(lo - half < table_xy - table_half + 0.01) or np.any(
            hi + half > table_xy + table_half - 0.01
        ):
            raise ValueError("Object sampling bounds must keep the entire object 1 cm inside the table.")
    separation = cfg["cube"]["size"] / 2 + np.asarray(target["size"]) / 2 + margin
    if not np.any(np.maximum(abs(cube_lo - target_hi), abs(cube_hi - target_lo)) > separation):
        raise ValueError("Sampling bounds cannot place the cube outside the target with clearance.")
    return cube_lo, cube_hi, target_lo, target_hi, separation


def sample_layout(cfg, rng, *, return_swapped=False):
    cube_lo, cube_hi, target_lo, target_hi, separation = layout_bounds(cfg)
    probability = float(cfg.get("layout", {}).get("swap_probability", 0.0))
    swapped = bool(rng.uniform() < probability) if probability > 0 else False
    if swapped:
        cube_lo, cube_hi, target_lo, target_hi = target_lo, target_hi, cube_lo, cube_hi
    for _ in range(1000):
        cube_xy = rng.uniform(cube_lo, cube_hi)
        target_xy = (
            rng.uniform(target_lo, target_hi)
            if "xy_min" in cfg["target"] or swapped else target_lo.copy()
        )
        if np.any(abs(cube_xy - target_xy) > separation):
            if return_swapped:
                return cube_xy, target_xy, swapped
            return cube_xy, target_xy
    raise RuntimeError("Could not sample separated cube and target positions in 1000 attempts.")
