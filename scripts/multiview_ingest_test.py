"""End-to-end test of native extraction -> adaptive SR -> enhanced extraction."""
import json
from pathlib import Path

from PIL import Image, ImageDraw

from multiview_enhance import classical_candidate
from multiview_ingest import ingest


def _sheet(path: Path):
    im = Image.new("RGBA", (900, 420), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for i, (x, warm, asym) in enumerate([(50, True, False), (360, True, True), (680, False, False)]):
        d.rounded_rectangle((x, 70, x + 130, 380), radius=14, fill=(70, 70, 82, 255))
        d.ellipse((x + 30, 30, x + 100, 100), fill=(190, 185, 180, 255))
        if warm:
            d.ellipse((x + 45, 45, x + 85, 75), fill=(224, 174, 150, 255))
        if asym:
            d.rectangle((x + 128, 150, x + 175, 220), fill=(70, 70, 82, 255))
    im.save(path)


def test_ingest_keeps_native_and_adds_enhanced_views(tmp_path):
    src = tmp_path / "sheet.png"
    _sheet(src)
    calls = []
    def runner(t):
        calls.append(1)
        return classical_candidate(t, 4), {"fake": True}
    doc = ingest(src, "Test", tmp_path / "views", tmp_path / "cache",
                 models=["fake-sr"], runner=runner, target_scale=1.5)
    assert doc["result"] == "enhanced"
    assert doc["enhancement"]["selected"] == "fake-sr"
    assert doc["enhanced"]["correspondence"]["all_views_correspond"] is True
    reg = json.loads((tmp_path / "views" / "views.json").read_text(encoding="utf-8"))
    ereg = json.loads((tmp_path / "views" / "enhanced" / "views" / "views.json").read_text(encoding="utf-8"))
    for k in ("front", "three_quarter", "back"):
        assert Path(reg["views"][k]["file"]).exists()
        assert Path(ereg["views"][k]["file"]).exists()
        assert reg["views"][k]["file"] != ereg["views"][k]["file"]
    assert (tmp_path / "views" / "ingest.json").exists()
    assert len(calls) == 1
