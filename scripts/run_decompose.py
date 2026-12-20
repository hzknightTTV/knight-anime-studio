"""Dual-scale See-through decomposition harness (Forge-compatible outputs).

Replicates forge-src/colab dual-scale flow on local ROCm/CUDA:
  full-body LayerDiff -> face-anchored 2x head crop LayerDiff ->
  Marigold depth (both) -> further_extr part extraction (both).
Measures wall time + peak VRAM/RAM per phase; writes metrics.json.

Usage (env-seethrough python, PYTHONPATH set internally):
  python scripts/run_decompose.py --input inputs/knight_operator.png \
    --out-full outputs/knight/full --out-head outputs/knight/head \
    --resolution 1024 --steps 18 --depth-resolution 512 --depth-steps 1 \
    --group-offload --tblr-split
"""
import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

LAB = Path(os.environ.get("KNIGHT_LAB_ROOT", Path(__file__).resolve().parent.parent))
for p in (LAB / "seethrough-src" / "common", LAB / "seethrough-src" / "inference", LAB / "seethrough-src"):
    sys.path.insert(0, str(p))
os.environ.setdefault("HF_HOME", r"G:\LocalLLM\huggingface-cache")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
# gfx1031 ROCm faults in VAE convs unless MIOpen uses its fast find mode (probe_vae_decode.py).
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

import cv2
import numpy as np
import torch
from PIL import Image

from utils.inference_utils import apply_layerdiff, apply_marigold, further_extr

try:
    from utils.inference_utils import release_pipelines
except ImportError:  # unpatched upstream has no release helper
    def release_pipelines():
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

from utils.torch_utils import seed_everything

torch.backends.cudnn.benchmark = False  # ROCm/MIOpen: heuristic kernels, avoid exhaustive autotune crashes
if os.environ.get("KNIGHT_VAE_CPU_DECODE", "0") == "1":
    torch.set_num_threads(min(8, os.cpu_count() or 8))  # 8 threads beats 24 (oversubscription)

REPO_LD = "layerdifforg/seethroughv0.0.2_layerdiff3d"
REPO_DP = "24yearsold/seethroughv0.0.1_marigold"


def vram_snapshot() -> dict:
    if not torch.cuda.is_available():
        return {}
    return {
        "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3),
        "current_allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 3),
    }


def timed(name: str, fn):
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    snap = vram_snapshot()
    print(f"[{name}] {dt:.1f}s vram={snap}", flush=True)
    return dt, snap


def head_crop(white_rgb: Image.Image, full_dir: Path, cid: str, src_name: str = "face.png"):
    """Square head crop centred on the face, clamped to [360, 560] px.

    ``src_name`` is the full-canvas layer used for the extent: the face layer
    normally, or head.png when the head group has not been run yet.
    """
    face_m = (np.asarray(Image.open(full_dir / src_name).convert("RGBA"))[:, :, 3] > 30)
    face_m[:24, :] = False; face_m[-24:, :] = False; face_m[:, :24] = False; face_m[:, -24:] = False
    n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(face_m.astype(np.uint8), 8)
    if n_cc > 1:
        best = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        face_m = (lbl == best)
    fys, fxs = np.where(face_m)
    if len(fys) == 0:
        raise ValueError(f"head_crop: {src_name} is empty")
    fcx, fcy = 0.5 * (fxs.min() + fxs.max()), 0.5 * (fys.min() + fys.max())
    fw, fh = max(1, int(fxs.max() - fxs.min())), max(1, int(fys.max() - fys.min()))
    span = int(max(fw, fh) * 2.55)
    span = max(360, min(560, span))
    W, H = white_rgb.size
    bx0 = max(0, min(W - span, int(round(fcx - span * 0.50))))
    by0 = max(0, min(H - span, int(round(fcy - span * 0.52))))
    return white_rgb.crop((bx0, by0, bx0 + span, by0 + span)), [bx0, by0, span]


def head_crop_from_matte(white_rgba: Image.Image):
    """Head crop from the character silhouette alone, for speculative parallel runs.

    Finds the neck as the narrowest smoothed row in the upper part of the
    figure, takes the region above it as the head, and applies the same
    span/centring rule as head_crop(). Returns (crop, [x0, y0, span]) or None.
    """
    a = np.asarray(white_rgba.convert("RGBA"))[:, :, 3] > 15
    a[:24, :] = False; a[-24:, :] = False; a[:, :24] = False; a[:, -24:] = False
    ys, xs = np.where(a)
    if len(ys) == 0:
        return None
    top = int(ys.min())
    height = int(ys.max()) - top + 1
    widths = np.array([(np.where(a[y])[0].max() - np.where(a[y])[0].min() + 1) if a[y].any() else 0
                       for y in range(top, top + height)], dtype=float)
    k = 9
    sm = np.convolve(widths, np.ones(k) / k, mode="same") if len(widths) >= k else widths
    lo = max(2, int(0.04 * height))
    hi = max(lo + 5, int(min(0.35 * height, len(sm) - 1)))
    neck_rel = lo + int(np.argmin(sm[lo:hi])) if hi > lo else int(0.18 * height)
    band = a[top: top + neck_rel + 1]
    hy, hx = np.where(band)
    if len(hy) == 0:
        return None
    x0, x1 = int(hx.min()), int(hx.max())
    y0, y1 = top + int(hy.min()), top + int(hy.max())
    fcx, fcy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    fw, fh = max(1, x1 - x0), max(1, y1 - y0)
    span = max(360, min(560, int(max(fw, fh) * 2.55)))
    W, H = white_rgba.size
    bx0 = max(0, min(W - span, int(round(fcx - span * 0.50))))
    by0 = max(0, min(H - span, int(round(fcy - span * 0.52))))
    return white_rgba.crop((bx0, by0, bx0 + span, by0 + span)), [bx0, by0, span]


HEAD_TAGS = ['headwear', 'face', 'irides', 'eyebrow', 'eyewhite', 'eyelash', 'eyewear', 'ears', 'earwear', 'nose', 'mouth']
BODY_TAGS = ['front hair', 'back hair', 'head', 'neck', 'neckwear', 'topwear', 'handwear', 'bottomwear',
             'legwear', 'footwear', 'tail', 'wings', 'objects']
# The PSD assembly reads these from the head dir as a head-crop square
# (decode_head_part_raw resizes to the crop box and pastes it back).
HEAD_PART_NAMES = ['ears', 'earwear', 'eyebrow', 'eyelash', 'irides', 'eyewhite', 'eyewear', 'nose', 'mouth']


def rebase_head_layers(head_dir: Path, box) -> int:
    """Convert full-canvas head-pass layers back to head-crop space.

    The split head pass composites its layers at head_xy on the full canvas
    (merge_groups docstring), but decode_head_part_raw reads head-dir layers as
    a crop square: a full-canvas mouth lands at (500,45) instead of (494,129)
    and the mouth stage then refuses the character. Cropping each head part to
    the head box and rescaling to 1024 restores the space the legacy
    non-split path wrote.
    """
    x0, y0, size = int(box[0]), int(box[1]), int(box[2])
    n = 0
    for name in HEAD_PART_NAMES:
        p = head_dir / f"{name}.png"
        if not p.exists():
            continue
        im = Image.open(p).convert("RGBA")
        if im.size != (1024, 1024):
            continue
        im.crop((x0, y0, x0 + size, y0 + size)).resize((1024, 1024), Image.Resampling.LANCZOS).save(p)
        n += 1
    return n


def merge_groups(full_dir: Path, head_dir: Path) -> None:
    """Cross-fill the two layer dirs after split-group passes.

    The head pass owns the detailed face layers (full canvas, pasted at the
    crop); the full pass owns the body layers. Both dirs need every tag for
    downstream repair / expression sheet / PSD export.
    """
    import shutil
    for tag in HEAD_TAGS:
        src = head_dir / f"{tag}.png"
        if src.exists():
            shutil.copy2(src, full_dir / f"{tag}.png")
    for tag in BODY_TAGS:
        src = full_dir / f"{tag}.png"
        if src.exists() and not (head_dir / f"{tag}.png").exists():
            shutil.copy2(src, head_dir / f"{tag}.png")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="")
    ap.add_argument("--char-id", default="")
    ap.add_argument("--out-full", default="", help="parent dir; <id> subdir created inside")
    ap.add_argument("--out-head", default="")
    ap.add_argument("--resolution", type=int, default=1024)
    ap.add_argument("--head-resolution", type=int, default=0,
                    help="0 = same as --resolution; 768 fits the 8 GB 4060 head pass")
    ap.add_argument("--steps", type=int, default=18)
    ap.add_argument("--head-steps", type=int, default=0, help="0 = steps-4")
    ap.add_argument("--depth-resolution", type=int, default=512)
    ap.add_argument("--depth-steps", type=int, default=1)
    ap.add_argument("--group-offload", action="store_true")
    ap.add_argument("--offload-stream", action="store_true",
                    help="group offload with stream prefetch (needs num_blocks_per_group=1)")
    ap.add_argument("--blocks-per-group", type=int, default=1)
    ap.add_argument("--tblr-split", action="store_true")
    ap.add_argument("--psd", action="store_true", help="also export a layered PSD via further_extr")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-head", action="store_true")
    # structural redundancy: the full pass only needs the body group and the
    # head pass only needs the head group - each UNet group was being run twice.
    ap.add_argument("--structure-opt", action="store_true",
                    help="skip the redundant UNet group in each pass and merge the layers")
    ap.add_argument("--matte-head", action="store_true",
                    help="derive the head crop from the source matte instead of the full-pass head layer")
    ap.add_argument("--parallel-head-gpu", type=int, default=-1,
                    help="run the head pass concurrently on this CUDA device index (implies structure-opt split)")
    ap.add_argument("--head-group-offload", action="store_true",
                    help="group offload for the head pass only (fits the 8 GB 4060)")
    ap.add_argument("--head-only", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--head-crop-file", default="", help=argparse.SUPPRESS)
    ap.add_argument("--head-xy", default="", help=argparse.SUPPRESS)
    ap.add_argument("--metrics-out", default="")
    # persistent worker: keep the pipelines hot across jobs (one model load per
    # session instead of one per character) and unload after an idle period so
    # interactive workloads get the GPU back.
    ap.add_argument("--serve", default="", help="job dir; run as a persistent worker")
    ap.add_argument("--idle-unload", type=int, default=240,
                    help="serve mode: seconds idle before releasing GPU memory")
    ap.add_argument("--job-poll", type=float, default=0.5)
    return ap


def run_job(args) -> None:
    if not (args.input and args.char_id and args.out_full):
        raise SystemExit("--input, --char-id and --out-full are required outside serve mode")
    head_steps = args.head_steps or max(4, args.steps - 4)
    src = Path(args.input)
    cid = args.char_id
    out_full = Path(args.out_full)
    work = LAB / "outputs" / "_harness" / cid
    (work / "inputs").mkdir(parents=True, exist_ok=True)

    im = Image.open(src).convert("RGBA")
    # aspect-preserving fit into the 1024 square, padded with white margins
    im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    white = Image.new("RGBA", (1024, 1024), (255, 255, 255, 255))
    white.alpha_composite(im, ((1024 - im.width) // 2, (1024 - im.height) // 2))
    src_rgb = work / "inputs" / f"{cid}.png"
    white.convert("RGB").save(src_rgb)

    out_head = Path(args.out_head) if args.out_head else None
    common = dict(resolution=args.resolution, disable_progressbar=False,
                  group_offload=args.group_offload, group_offload_stream=args.offload_stream,
                  num_blocks_per_group=args.blocks_per_group)
    head_res = args.head_resolution or args.resolution
    # The 8 GB 4060 can only hold the head pass with group offload; the parent
    # full pass may run without it.
    head_offload = args.head_group_offload or args.group_offload
    head_common = dict(common, infer_resolution=head_res, group_offload=head_offload)

    if args.head_only:
        # Child process of a parallel run: only the head UNet group, on an
        # externally supplied crop (source-pixel coordinates).
        xy = [int(v) for v in args.head_xy.split(",")]
        himg = np.array(Image.open(args.head_crop_file).convert("RGBA"))
        metrics = {"char": cid, "mode": "head-only", "phases": {}}

        def _head_only():
            seed_everything(args.seed)
            with torch.inference_mode():
                apply_layerdiff(str(src_rgb), REPO_LD, save_dir=str(out_head), seed=args.seed,
                                num_inference_steps=head_steps, groups=(1,),
                                head_img=himg, head_xy=xy, **head_common)
        dt, snap = timed("head-only LayerDiff", _head_only)
        metrics["phases"]["head_layerdiff"] = {"sec": round(dt, 1), **snap}
        print("[harness] METRICS_JSON:", json.dumps(metrics), flush=True)
        if args.metrics_out:
            Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.metrics_out).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print("HARNESS_OK", flush=True)
        return

    split = args.structure_opt or args.parallel_head_gpu >= 0
    metrics = {"char": cid, "input": str(src), "resolution": args.resolution,
               "steps": args.steps, "head_steps": head_steps,
               "depth_resolution": args.depth_resolution, "depth_steps": args.depth_steps,
               "group_offload": args.group_offload, "seed": args.seed,
               "structure_opt": split, "parallel_head_gpu": args.parallel_head_gpu,
               "phases": {}}
    print(f"[harness] {cid} res={args.resolution} steps={args.steps} head_steps={head_steps} "
          f"group_offload={args.group_offload} cuda={torch.cuda.is_available()} "
          f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-'}", flush=True)

    full_dir = out_full / cid
    head_dir = (out_head / cid) if out_head else None
    head_rgb_path = None
    head_xy = None
    child = None

    crop = None
    if split and out_head and (args.parallel_head_gpu >= 0 or args.matte_head):
        # In parallel mode the head crop must exist before the full pass, so it
        # comes from the matte; sequentially it is derived after the full pass.
        crop_box = head_crop_from_matte(white)
        if crop_box is None:
            raise SystemExit("matte head crop failed: empty silhouette")
        crop, box = crop_box
        crop_source = "matte"
        if crop is not None:
            metrics["head_crop_box"] = box
            metrics["head_crop_source"] = crop_source
            head_dir.mkdir(parents=True, exist_ok=True)
            # Forge's --seethrough-head-dir requires head_crop_meta.json with the
            # crop box in ORIGINAL image coordinates (x0, y0, x1, y1).
            (head_dir / "head_crop_meta.json").write_text(
                json.dumps({"box": [box[0], box[1], box[0] + box[2], box[1] + box[2]]}),
                encoding="utf-8")
            work_head_in = work / "head_inputs"
            work_head_in.mkdir(parents=True, exist_ok=True)
            head_rgb_path = work_head_in / f"{cid}.png"
            crop.resize((1024, 1024), Image.Resampling.LANCZOS).save(head_rgb_path)
            head_xy = [box[0], box[1]]
            print(f"[head_crop] box={box} source={crop_source}", flush=True)
        if args.parallel_head_gpu >= 0 and crop is not None:
            # Launch the head pass on the other GPU BEFORE the full pass.
            crop_file = work_head_in / f"{cid}_crop.png"
            crop.save(crop_file)
            cmd = [sys.executable, str(Path(__file__).resolve()), "--input", str(src_rgb),
                   "--char-id", cid, "--out-full", str(out_full), "--out-head", str(args.out_head),
                   "--resolution", str(args.resolution), "--steps", str(args.steps),
                   "--head-steps", str(head_steps), "--head-only",
                   "--head-crop-file", str(crop_file), "--head-xy", f"{box[0]},{box[1]}",
                   "--seed", str(args.seed), "--blocks-per-group", str(args.blocks_per_group),
                   "--head-resolution", str(head_res)]
            if head_offload:
                cmd.append("--group-offload")
            if args.offload_stream:
                cmd.append("--offload-stream")
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(args.parallel_head_gpu)
            env["PYTHONUNBUFFERED"] = "1"
            child = subprocess.Popen(cmd, env=env)
            print(f"[parallel] head pass launched on CUDA device {args.parallel_head_gpu} "
                  f"(pid {child.pid})", flush=True)

    def _full():
        seed_everything(args.seed)
        with torch.inference_mode():
            apply_layerdiff(str(src_rgb), REPO_LD, save_dir=str(out_full), seed=args.seed,
                            num_inference_steps=args.steps, groups=(0,) if split else (0, 1),
                            **common)
    dt, snap = timed("1/4 full LayerDiff", _full)
    metrics["phases"]["full_layerdiff"] = {"sec": round(dt, 1), **snap}

    if split and out_head:
        if head_rgb_path is None:
            # sequential split: the body pass has produced head.png by now
            crop, box = head_crop(white.convert("RGB"), full_dir, cid, src_name="head.png")
            metrics["head_crop_box"] = box
            metrics["head_crop_source"] = "head.png"
            head_dir.mkdir(parents=True, exist_ok=True)
            (head_dir / "head_crop_meta.json").write_text(
                json.dumps({"box": [box[0], box[1], box[0] + box[2], box[1] + box[2]]}),
                encoding="utf-8")
            work_head_in = work / "head_inputs"
            work_head_in.mkdir(parents=True, exist_ok=True)
            head_rgb_path = work_head_in / f"{cid}.png"
            crop.resize((1024, 1024), Image.Resampling.LANCZOS).save(head_rgb_path)
            head_xy = [box[0], box[1]]
            print(f"[head_crop] box={box} source=head.png", flush=True)
        if child is not None:
            rc = child.wait()
            metrics["head_child_rc"] = rc
            metrics["phases"]["head_layerdiff"] = {"sec": 0.0, "note": "parallel child"}
            if rc != 0:
                raise SystemExit(f"parallel head pass failed rc={rc}")
        else:
            def _head():
                seed_everything(args.seed)
                with torch.inference_mode():
                    apply_layerdiff(str(head_rgb_path), REPO_LD, save_dir=str(args.out_head),
                                    seed=args.seed, num_inference_steps=head_steps, groups=(1,),
                                    head_img=np.array(crop), head_xy=head_xy, **head_common)
            dt, snap = timed("2/4 head LayerDiff", _head)
            metrics["phases"]["head_layerdiff"] = {"sec": round(dt, 1), **snap}
        n_rebased = rebase_head_layers(head_dir, box)
        print(f"[head_rebase] {n_rebased} head part(s) -> crop space box={box}", flush=True)
        merge_groups(full_dir, head_dir)
        print("[merge] head layers -> full dir, body layers -> head dir", flush=True)
    elif not args.skip_head and out_head:
        # legacy path: the full call already ran both groups; run the head call
        # exactly as before (both groups on the crop) for a fair A/B.
        if head_rgb_path is None:
            crop, box = head_crop(white.convert("RGB"), full_dir, cid)
            work_head_in = work / "head_inputs"
            work_head_in.mkdir(parents=True, exist_ok=True)
            head_rgb_path = work_head_in / f"{cid}.png"
            crop.resize((1024, 1024), Image.Resampling.LANCZOS).save(head_rgb_path)
            metrics["head_crop_box"] = box
            (out_head / cid).mkdir(parents=True, exist_ok=True)
            (out_head / cid / "head_crop_meta.json").write_text(
                json.dumps({"box": [box[0], box[1], box[0] + box[2], box[1] + box[2]]}),
                encoding="utf-8")

        def _head_legacy():
            seed_everything(args.seed)
            with torch.inference_mode():
                apply_layerdiff(str(head_rgb_path), REPO_LD, save_dir=str(args.out_head),
                                seed=args.seed, num_inference_steps=head_steps, **common)
        dt, snap = timed("2/4 head LayerDiff", _head_legacy)
        metrics["phases"]["head_layerdiff"] = {"sec": round(dt, 1), **snap}
    release_pipelines()

    def _depth_extract():
        seed_everything(args.seed)
        with torch.inference_mode():
            apply_marigold(str(src_rgb), REPO_DP, save_dir=str(out_full), seed=args.seed,
                           disable_progressbar=False, resolution=args.depth_resolution,
                           num_inference_steps=args.depth_steps, group_offload=False)
            if head_rgb_path is not None and out_head:
                seed_everything(args.seed)
                apply_marigold(str(head_rgb_path), REPO_DP, save_dir=str(out_head), seed=args.seed,
                               disable_progressbar=False, resolution=args.depth_resolution,
                               num_inference_steps=args.depth_steps, group_offload=False)
        release_pipelines()
        further_extr(str(full_dir), rotate=False, save_to_psd=args.psd, tblr_split=args.tblr_split)
        if out_head and head_rgb_path is not None:
            further_extr(str(out_head / cid), rotate=False, save_to_psd=args.psd, tblr_split=args.tblr_split)
    dt, snap = timed("3-4/4 depth+extract", _depth_extract)
    metrics["phases"]["depth_extract"] = {"sec": round(dt, 1), **snap}
    metrics["total_sec"] = round(sum(p["sec"] for p in metrics["phases"].values()), 1)

    layers = sorted(p.name for p in full_dir.glob("*.png"))
    metrics["full_layers"] = layers
    if out_head:
        metrics["head_layers"] = sorted(p.name for p in (out_head / cid).glob("*.png"))
    print("[harness] full layers:", layers, flush=True)
    if out_head:
        print("[harness] head layers:", metrics.get("head_layers"), flush=True)
    print("[harness] METRICS_JSON:", json.dumps(metrics), flush=True)
    if args.metrics_out:
        Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics_out).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    gc.collect()
    print("HARNESS_OK", flush=True)


def log_line(logp: Path, msg: str) -> None:
    print(msg, flush=True)
    with open(logp, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def free_vram_gb() -> float:
    """Free GPU memory in GB, or -1 when unknown (never guess)."""
    try:
        import torch
        if torch.cuda.is_available():
            free, _ = torch.cuda.mem_get_info()
            return free / 1e9
    except Exception:
        pass
    return -1.0


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
        if h:
            ctypes.windll.kernel32.CloseHandle(h)
            return True
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def serve_loop(ap: argparse.ArgumentParser, args) -> None:
    """Persistent worker: keep pipelines hot, run job files one at a time."""
    job_dir = Path(args.serve)
    job_dir.mkdir(parents=True, exist_ok=True)
    logp = job_dir / "worker.log"
    heartbeat = job_dir / "worker.heartbeat"
    # One worker per job dir: two workers share the heartbeat file, silently
    # split the queue and exhaust the GPU (measured: a job waited forever on
    # "0.0 GB free" while two idle workers each held the models).
    lockp = job_dir / "worker.lock"
    if lockp.exists():
        try:
            other = int(lockp.read_text(encoding="utf-8").split()[0])
        except (OSError, ValueError, IndexError):
            other = 0
        if other and other != os.getpid() and _pid_alive(other):
            log_line(logp, f"[worker] another worker is alive (pid {other}) - refusing to start")
            raise SystemExit(2)
    lockp.write_text(f"{os.getpid()} {time.time():.0f}", encoding="utf-8")

    def beat() -> None:
        # heartbeat must stay fresh DURING a long job, or clients think we died
        while True:
            try:
                heartbeat.write_text(f"{os.getpid()} {time.time():.0f}", encoding="utf-8")
            except OSError:
                pass
            time.sleep(10)

    import threading
    threading.Thread(target=beat, daemon=True).start()
    log_line(logp, f"[worker] listening in {job_dir} (pid {os.getpid()}, idle-unload {args.idle_unload}s)")
    last_active = time.time()
    unloaded = False
    while True:
        jobs = sorted(job_dir.glob("*.job.json"))
        live = [j for j in jobs if not j.with_name(j.name.replace(".job.json", ".result.json")).exists()]
        if not live:
            if not unloaded and args.idle_unload > 0 and time.time() - last_active > args.idle_unload:
                from utils.inference_utils import release_pipelines
                release_pipelines()
                unloaded = True
                log_line(logp, "[worker] idle - released GPU pipelines (yielding the GPU)")
            time.sleep(args.job_poll)
            continue
        jobp = live[0]
        resultp = jobp.with_name(jobp.name.replace(".job.json", ".result.json"))
        try:
            job = json.loads(jobp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            resultp.write_text(json.dumps({"id": jobp.stem, "ok": False, "error": f"bad job: {e}"}), encoding="utf-8")
            jobp.unlink(missing_ok=True)
            continue
        jid = job.get("id", jobp.stem)
        need = float(job.get("min_vram_gb", 0) or 0)
        free = free_vram_gb()
        # A warm worker already owns the models on the GPU - its own residency
        # must not count against the job (measured: every warm job waited
        # forever on "0.0 GB free"). Only gate a cold worker.
        import utils.inference_utils as _iu
        warm = _iu.layerdiff_pipeline is not None or _iu.marigold_pipeline is not None
        if need > 0 and not warm and 0 <= free < need:
            log_line(logp, f"[worker] job {jid} waiting: {free:.1f} GB free < {need} GB needed (interactive load)")
            time.sleep(5)
            continue
        log_line(logp, f"[worker] job {jid} start {time.strftime('%H:%M:%S')}")
        t0 = time.time()
        ok, err = True, ""
        try:
            for k, v in (job.get("env") or {}).items():
                os.environ[str(k)] = str(v)
            jargs = ap.parse_args([str(t) for t in job.get("args", [])])
            run_job(jargs)
        except SystemExit as e:
            ok, err = False, f"SystemExit({e.code})"
        except Exception as e:  # keep the worker alive on a bad job
            import traceback
            ok, err = False, f"{type(e).__name__}: {e}"
            log_line(logp, traceback.format_exc()[-1500:])
        unloaded = False
        last_active = time.time()
        resultp.write_text(json.dumps({"id": jid, "ok": ok, "error": err,
                                       "sec": round(time.time() - t0, 1),
                                       "finished": time.strftime("%Y-%m-%d %H:%M:%S")}),
                           encoding="utf-8")
        jobp.unlink(missing_ok=True)
        log_line(logp, f"[worker] job {jid} {'OK' if ok else 'FAIL ' + err} in {round(time.time() - t0, 1)}s")


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()
    if args.serve:
        serve_loop(ap, args)
    else:
        run_job(args)


if __name__ == "__main__":
    main()
