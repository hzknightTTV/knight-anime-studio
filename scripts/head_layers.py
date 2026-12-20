"""Head-crop layer helpers shared by run_decompose (kept torch-free for tests).

The split head pass composites its layers on the FULL canvas at head_xy, but
the PSD assembly (`decode_head_part_raw`) reads head-dir layers as a head-crop
square. A full-canvas mouth then lands at (500,45) instead of (494,129) and the
mouth stage refuses the character. rebase_head_layers converts the head parts
back to the space the assembly expects.
"""
from pathlib import Path

from PIL import Image

# The nine head parts the PSD assembly reads from the head dir
# (stages_a.pion head_specs). Other head-dir files are never consumed there.
HEAD_PART_NAMES = ['ears', 'earwear', 'eyebrow', 'eyelash', 'irides', 'eyewhite', 'eyewear', 'nose', 'mouth']


def rebase_head_layers(head_dir: Path, box, names=None) -> int:
    """Crop head layers to the head box and rescale to 1024 (returns count).

    box = [x0, y0, size] as produced by the head crop.
    """
    head_dir = Path(head_dir)
    x0, y0, size = int(box[0]), int(box[1]), int(box[2])
    if size <= 0:
        return 0
    n = 0
    for name in (HEAD_PART_NAMES if names is None else names):
        p = head_dir / f"{name}.png"
        if not p.exists():
            continue
        im = Image.open(p).convert("RGBA")
        if im.size != (1024, 1024):
            continue
        im.crop((x0, y0, x0 + size, y0 + size)).resize((1024, 1024), Image.Resampling.LANCZOS).save(p)
        n += 1
    return n
