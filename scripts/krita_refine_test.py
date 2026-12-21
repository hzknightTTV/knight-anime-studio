"""Tests for host-side Krita refinement ops + plugin install (no Krita GUI)."""
import numpy as np

from krita_refine import (aa_alpha, edge_decontaminate, install_plugin,
                          purge_foreign, refine_layer, split_locks)


def _silver_hair_with_skin_spot():
    t = np.zeros((40, 60, 4), np.uint8)
    t[5:35, 5:55] = [220, 222, 228, 255]          # silver hair R-B ~ -8
    t[15:20, 25:35] = [235, 205, 195, 255]        # skin-coloured contamination
    t[4, 5:55] = [220, 222, 228, 120]             # semi-transparent edge row
    return t


def test_purge_foreign_removes_warm_pixels_inside_hair():
    t = _silver_hair_with_skin_spot()
    out, rep = purge_foreign(t, warmth_thresh=12)
    # interior-only: warm pixels in the solid interior drop (edge strand
    # shading at the alpha boundary would be kept)
    assert 20 <= rep["foreign_px"] <= 50
    assert out[17, 30, 3] == 0                     # contamination dropped
    assert out[10, 10, 3] == 255                   # real hair kept


def test_edge_decontaminate_rebuilds_edge_rgb_from_interior():
    t = _silver_hair_with_skin_spot()
    t[4, 10] = [235, 120, 110, 128]                # reddish bleed on the edge
    out, rep = edge_decontaminate(t)
    assert rep["edge_px"] > 0
    # edge pixel now close to the silver interior colour, not the bleed
    assert abs(int(out[4, 10, 0]) - 220) < 12
    assert out[10, 10, 0] == 220                   # interior untouched


def test_aa_alpha_smooths_only_the_edge_band():
    t = _silver_hair_with_skin_spot()
    out, rep = aa_alpha(t)
    assert out[20, 30, 3] == 255                   # interior stays opaque
    assert out[0, 0, 3] == 0                       # far exterior stays empty
    assert rep["band_px"] > 0


def test_split_locks_separates_bridge_connected_regions():
    t = np.zeros((60, 90, 4), np.uint8)
    t[10:50, 8:35] = [220, 222, 228, 255]
    t[10:50, 55:82] = [215, 218, 224, 255]
    t[28:32, 35:55] = [218, 220, 226, 255]         # thin bridge between locks
    locks, rep = split_locks(t, min_area=200, erode_px=2)
    assert rep["locks"] >= 2
    assert all(i["pixels"] > 0 for i in rep["items"])
    total = sum(i["pixels"] for i in rep["items"])
    assert total == int((t[..., 3] > 128).sum())  # every mask pixel assigned once


def test_refine_layer_pipeline_reports_all_stages():
    t = _silver_hair_with_skin_spot()
    _, info = refine_layer(t, split=True, min_lock_area=100, aa=True)
    assert set(info["report"]) == {"purge", "decontaminate", "aa_alpha", "split_locks"}
    assert info["report"]["purge"]["foreign_px"] >= 20


def test_install_plugin_copies_package_and_desktop(tmp_path):
    info = install_plugin(dest_root=tmp_path)
    dest = tmp_path / "knight_polish"
    desktop = tmp_path / "kritapykrita_knight_polish.desktop"
    assert (dest / "__init__.py").exists()
    assert (dest / "knight_polish.py").exists()
    assert desktop.exists()
    assert info["id"] == "knight_polish"
