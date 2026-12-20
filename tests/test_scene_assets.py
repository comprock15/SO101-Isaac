import json

import numpy as np

from so101_lab.config import ROOT, load_config
from so101_lab.scene_assets import registered_scene


def test_registered_table_matches_physical_support():
    cfg = load_config()
    path = ROOT / cfg["scene"]["scene_json"]
    scene = json.loads(path.read_text())
    support_z = cfg["table"]["center"][2] + cfg["table"]["size"][2] / 2
    meshes = registered_scene(
        path.parent / "background_registered.glb",
        scene["groundplane_in_sim"]["point"], support_z,
    )
    table = next(m["points"] for m in meshes if m["name"] == "planar_tabletop")
    lo, hi = table.min(0), table.max(0)
    np.testing.assert_allclose(table[:, 2], support_z, atol=1e-6)
    np.testing.assert_allclose(
        (lo[:2] + hi[:2]) / 2, cfg["table"]["center"][:2], atol=1e-6
    )
    np.testing.assert_allclose(hi[:2] - lo[:2], cfg["table"]["size"][:2], atol=1e-6)
    assert {m["name"] for m in meshes} == {"planar_tabletop", "visual_context"}
    for mesh in meshes:
        assert len(mesh["indices"]) % 3 == 0
        assert mesh["indices"].max() < len(mesh["points"])
        assert mesh["uv"].shape == (len(mesh["points"]), 2)
        assert np.isfinite(mesh["points"]).all()
        assert ((mesh["uv"] >= 0) & (mesh["uv"] <= 1)).all()
        assert mesh["texture"].startswith(b"\x89PNG\r\n\x1a\n")
