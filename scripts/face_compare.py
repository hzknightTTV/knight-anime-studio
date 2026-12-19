"""Facial close-up comparison: source | layers | composite | live render (same scale)."""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

LAB = Path(r"D:\ChatGPT-Work\knight\knight-2d-lab")
D = LAB / "outputs" / "studio" / "knight_operator"
HEAD = D / "head" / "knight_operator"
SHOT = Path(sys.argv[1]) if len(sys.argv) > 1 else None
OUT = D / "compare" / "face_compare.png"
H = 560


def tile(label, im, box=None, scale=1.0):
    im = im.convert("RGBA")
    if box:
        im = im.crop(box)
    if scale != 1.0:
        im = im.resize((int(im.width * scale), int(im.height * scale)), Image.Resampling.NEAREST if scale > 4 else Image.Resampling.LANCZOS)
    w = int(im.width * H / im.height)
    im = im.resize((w, H), Image.Resampling.LANCZOS)
    c = Image.new("RGBA", (w, H + 24), (14, 14, 18, 255))
    c.alpha_composite(im, (0, 24))
    ImageDraw.Draw(c).text((6, 4), label, fill=(235, 235, 235, 255))
    return c


tiles = []
art = Image.open(D / "art.png")
# face region of the source art (832x1248): head occupies roughly the top 18%
aw, ah = art.size
tiles.append(tile("source art face", art, (int(aw * 0.38), int(ah * 0.02), int(aw * 0.62), int(ah * 0.16))))
for name in ("face", "mouth", "eyewhite", "irides", "eyelash"):
    p = HEAD / f"{name}.png"
    if p.exists():
        im = Image.open(p)
        tiles.append(tile(f"layer {name}", im, (int(im.width * 0.30), int(im.height * 0.05), int(im.width * 0.70), int(im.height * 0.30))))
p = D / "expressions" / "eyes_open.png"
if p.exists():
    im = Image.open(p)
    tiles.append(tile("neutral composite", im, (int(im.width * 0.30), int(im.height * 0.05), int(im.width * 0.70), int(im.height * 0.30))))
if SHOT and SHOT.exists():
    im = Image.open(SHOT)
    # face of the stage render: center-top area
    w, h = im.size
    tiles.append(tile("live render", im, (int(w * 0.47), int(h * 0.18), int(w * 0.55), int(h * 0.32))))

sheet = Image.new("RGBA", (sum(t.width for t in tiles) + 8 * (len(tiles) - 1), max(t.height for t in tiles)), (8, 8, 10, 255))
x = 0
for t in tiles:
    sheet.alpha_composite(t, (x, 0))
    x += t.width + 8
OUT.parent.mkdir(parents=True, exist_ok=True)
sheet.convert("RGB").save(OUT)
print(f"[face] -> {OUT} ({sheet.width}x{sheet.height})")
