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


def head_crop(white_rgb: Image.Image, full_dir: Path, cid: str):
    face_m = (np.asarray(Image.open(full_dir / "face.png").convert("RGBA"))[:, :, 3] > 30)
    face_m[:24, :] = False; face_m[-24:, :] = False; face_m[:, :24] = False; face_m[:, -24:] = False
    n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(face_m.astype(np.uint8), 8)
    if n_cc > 1:
        best = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        face_m = (lbl == best)
    fys, fxs = np.where(face_m)
    fcx, fcy = 0.5 * (fxs.min() + fxs.max()), 0.5 * (fys.min() + fys.max())
    fw, fh = max(1, int(fxs.max() - fxs.min())), max(1, int(fys.max() - fys.min()))
    span = int(max(fw, fh) * 2.55)
    span = max(360, min(560, span))
    W, H = white_rgb.size
    bx0 = max(0, min(W - span, int(round(fcx - span * 0.50))))
    by0 = max(0, min(H - span, int(round(fcy - span * 0.52))))
    return white_rgb.crop((bx0, by0, bx0 + span, by0 + span)), [bx0, by0, span]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="")
    ap.add_argument("--char-id", default="")
    ap.add_argument("--out-full", default="", help="parent dir; <id> subdir created inside")
    ap.add_argument("--out-head", default="")
    ap.add_argument("--resolution", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=18)
    ap.add_argument("--head-steps", type=int, default=0, help="0 = steps-4")
    ap.add_argument("--depth-resolution", type=int, default=512)
    ap.add_argument("--depth-steps", type=int, default=1)
    ap.add_argument("--group-offload", action="store_true")
    ap.add_argument("--tblr-split", action="store_true")
    ap.add_argument("--psd", action="store_true", help="also export a layered PSD via further_extr")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-head", action="store_true")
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

    metrics = {"char": cid, "input": str(src), "resolution": args.resolution,
               "steps": args.steps, "head_steps": head_steps,
               "depth_resolution": args.depth_resolution, "depth_steps": args.depth_steps,
               "group_offload": args.group_offload, "seed": args.seed, "phases": {}}
    print(f"[harness] {cid} res={args.resolution} steps={args.steps} head_steps={head_steps} "
          f"group_offload={args.group_offload} cuda={torch.cuda.is_available()} "
          f"device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-'}", flush=True)

    full_dir = out_full / cid
    def _full():
        seed_everything(args.seed)
        with torch.inference_mode():
            apply_layerdiff(str(src_rgb), REPO_LD, save_dir=str(out_full), seed=args.seed,
                            resolution=args.resolution, disable_progressbar=False,
                            num_inference_steps=args.steps, group_offload=args.group_offload)
    dt, snap = timed("1/4 full LayerDiff", _full)
    metrics["phases"]["full_layerdiff"] = {"sec": round(dt, 1), **snap}

    head_rgb_path = None
    out_head = Path(args.out_head) if args.out_head else None
    if not args.skip_head and out_head:
        crop, box = head_crop(white.convert("RGB"), full_dir, cid)
        work_head_in = work / "head_inputs"
        work_head_in.mkdir(parents=True, exist_ok=True)
        head_rgb_path = work_head_in / f"{cid}.png"
        crop.resize((1024, 1024), Image.Resampling.LANCZOS).save(head_rgb_path)
        metrics["head_crop_box"] = box
        # Forge's --seethrough-head-dir requires head_crop_meta.json with the
        # crop box in ORIGINAL image coordinates (x0, y0, x1, y1).
        head_meta_dir = out_head / cid
        head_meta_dir.mkdir(parents=True, exist_ok=True)
        (head_meta_dir / "head_crop_meta.json").write_text(
            json.dumps({"box": [box[0], box[1], box[0] + box[2], box[1] + box[2]]}),
            encoding="utf-8")
        print(f"[head_crop] box={box}", flush=True)

        def _head():
            seed_everything(args.seed)
            with torch.inference_mode():
                apply_layerdiff(str(head_rgb_path), REPO_LD, save_dir=str(out_head), seed=args.seed,
                                resolution=args.resolution, disable_progressbar=False,
                                num_inference_steps=head_steps, group_offload=args.group_offload)
        dt, snap = timed("2/4 head LayerDiff", _head)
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


def serve_loop(ap: argparse.ArgumentParser, args) -> None:
    """Persistent worker: keep pipelines hot, run job files one at a time."""
    job_dir = Path(args.serve)
    job_dir.mkdir(parents=True, exist_ok=True)
    logp = job_dir / "worker.log"
    heartbeat = job_dir / "worker.heartbeat"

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
        if need > 0 and 0 <= free < need:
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
