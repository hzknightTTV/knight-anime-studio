"""Hardware discovery for HYDRA routing in KNIGHT Anime Studio.

Finds the GPUs actually present on this host and classifies them, so the image
router can automatically enable a CUDA worker the moment an NVIDIA card (the
planned RTX 2060 12GB) is installed on HZKNIGHT - without a config edit.

Sources, in order of trust:
  1. nvidia-smi (authoritative for NVIDIA: name, VRAM, driver)
  2. torch.cuda in candidate interpreters (tells us whether a *runtime* exists,
     not just the card)
  3. WMI Win32_VideoController (fallback: sees AMD/Intel/virtual adapters)

Output: studio/hardware.json  (tracked snapshot, regenerate with --write)

Usage:
  python scripts/gpu_discovery.py            # human summary
  python scripts/gpu_discovery.py --json     # machine readable
  python scripts/gpu_discovery.py --write    # update studio/hardware.json
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
HARDWARE_PATH = LAB / "studio" / "hardware.json"
# Isolated G:-only CUDA 12.6 environment for the local RTX 2060 (AMD/ROCm envs stay untouched).
CUDA_ENV_PY = Path(os.environ.get("KNIGHT_CUDA_PY", r"G:\Grijalva Studio\tools\cuda126-venv\Scripts\python.exe"))

# Known cards -> routing roles. Memory is a hint, the name is authoritative.
KNOWN = {
    "RTX 2060": {"id": "rtx_2060", "vendor": "nvidia", "tier": "fast_sdxl",
                 "roles": ["sdxl", "decompose", "refine", "cuda_worker"],
                 "note": "12GB matches the lab's benchmark worker (ALONSO)"},
    "RTX 4060": {"id": "rtx_4060", "vendor": "nvidia", "tier": "fast_sdxl",
                 "roles": ["sdxl", "refine"], "note": "8GB: no See-through decomposition"},
    "RX 6700 XT": {"id": "rx_6700xt", "vendor": "amd", "arch": "gfx1031",
                   "tier": "local_main", "roles": ["sdxl", "comfyui", "vulkan", "rocm"]},
}


def classify(name: str) -> dict:
    for key, meta in KNOWN.items():
        if key.lower() in (name or "").lower():
            return dict(meta)
    vendor = "nvidia" if "nvidia" in (name or "").lower() else \
        "amd" if "amd" in (name or "").lower() or "radeon" in (name or "").lower() else "other"
    return {"id": "unknown", "vendor": vendor, "tier": "unknown", "roles": []}


def nvidia_smi() -> list:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        r = subprocess.run([exe, "--query-gpu=index,name,memory.total,driver_version",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30)
    except Exception:
        return []
    out = []
    for line in (r.stdout or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4 and parts[0].isdigit():
            out.append({"source": "nvidia-smi", "index": int(parts[0]), "name": parts[1],
                        "memory_gb": round(float(parts[2]) / 1024, 1), "driver": parts[3],
                        "backend": "cuda"})
    return out


def wmi_adapters() -> list:
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command",
                            "Get-CimInstance Win32_VideoController | "
                            "Select-Object Name,DriverVersion,AdapterRAM | ConvertTo-Json -Compress"],
                           capture_output=True, text=True, timeout=60)
        data = json.loads((r.stdout or "[]").strip() or "[]")
        if isinstance(data, dict):
            data = [data]
        out = []
        for d in data:
            name = d.get("Name", "")
            if not name or "virtual display" in name.lower():
                continue
            out.append({"source": "wmi", "name": name, "driver": d.get("DriverVersion", ""),
                        "memory_gb": round((d.get("AdapterRAM") or 0) / 1e9, 1),
                        "backend": "rocm" if "radeon" in name.lower() else
                                   "cuda" if "nvidia" in name.lower() else "other"})
        return out
    except Exception:
        return []


def torch_devices(py: Path) -> list:
    """CUDA devices visible to a candidate interpreter (the runtime, not the card)."""
    if not py.exists():
        return []
    code = ("import json,torch;"
            "d=[{'index':i,'name':torch.cuda.get_device_name(i),"
            "'memory_gb':round(torch.cuda.get_device_properties(i).total_memory/1e9,1),"
            "'cc':list(torch.cuda.get_device_capability(i))} "
            "for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else [];"
            "print(json.dumps({'torch':torch.__version__,'hip':getattr(torch.version,'hip',None),"
            "'cuda':torch.version.cuda,'devices':d}))")
    try:
        r = subprocess.run([str(py), "-c", code], capture_output=True, text=True, timeout=180)
        return [json.loads((r.stdout or "{}").strip() or "{}")]
    except Exception:
        return []


def candidate_pythons() -> list:
    candidates = [LAB / "env-cuda" / "Scripts" / "python.exe",
                  CUDA_ENV_PY,
                  LAB / "env-seethrough" / "Scripts" / "python.exe",
                  LAB / "env-comfy" / "Scripts" / "python.exe"]
    seen, out = set(), []
    for py in candidates:
        key = str(py).lower()
        if key not in seen:
            seen.add(key)
            out.append(py)
    return out


def discover() -> dict:
    devices = nvidia_smi()
    seen = {(d["name"].lower(), d["backend"]) for d in devices}
    for d in wmi_adapters():
        if (d["name"].lower(), d["backend"]) not in seen:
            devices.append({**d, "index": len(devices)})
    for d in devices:
        d.update(classify(d["name"]))
    runtimes = []
    for py in candidate_pythons():
        for rt in torch_devices(py):
            if rt:
                runtime = {"python": str(py),
                           "backend": "rocm" if rt.get("hip") else ("cuda" if rt.get("cuda") else "unknown"),
                           **rt}
                runtimes.append(runtime)
    # WMI AdapterRAM is 32-bit truncated (a 12GB card can read as 4.3GB); trust
    # the runtime's total_memory when the same card is visible to torch.
    for d in devices:
        for rt in runtimes:
            for td in rt.get("devices", []):
                if td["name"].split()[0].lower() in d["name"].lower():
                    d["memory_gb"] = td["memory_gb"]
                    d["memory_source"] = "torch"
    cuda_runtime = any(rt.get("devices") and not rt.get("hip") for rt in runtimes)
    return {
        "schema": "knight_anime_studio/hardware/1",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "host": "HZKNIGHT",
        "devices": devices,
        "runtimes": runtimes,
        "backends": {
            "cuda_hardware": any(d.get("vendor") == "nvidia" for d in devices),
            "cuda_runtime": cuda_runtime,
            "rocm": any(rt.get("hip") for rt in runtimes),
            "vulkan": (Path(r"D:\ChatGPT-Work\kn\stable-diffusion.cpp\build\bin\Release\sd-cli.exe").exists()),
        },
        "routing": {
            "local_cuda": {"hardware": any(d.get("vendor") == "nvidia" for d in devices),
                            "usable": cuda_runtime,
                            "backend": "cuda",
                            "python": str(CUDA_ENV_PY)},
            "local_rocm": {"hardware": any(d.get("arch") == "gfx1031" for d in devices),
                            "usable": any(rt.get("hip") for rt in runtimes),
                            "backend": "rocm"},
        },
    }


def summary(doc: dict) -> str:
    lines = [f"host {doc['host']}  generated {doc['generated']}"]
    for d in doc["devices"]:
        lines.append(f"  GPU  index={d.get('index')}  {d['name']}  "
                     f"{d.get('memory_gb')}GB  backend={d.get('backend')}  tier={d.get('tier')}  "
                     f"roles={','.join(d.get('roles', [])) or '-'}")
    for rt in doc["runtimes"]:
        lines.append(f"  RT   {Path(rt['python']).parent.parent.name}  backend={rt.get('backend')}  torch={rt.get('torch')}  "
                     f"hip={rt.get('hip')}  cuda={rt.get('cuda')}  devices={len(rt.get('devices', []))}")
    b = doc["backends"]
    lines.append(f"  backends cuda_hardware={b['cuda_hardware']} cuda_runtime={b['cuda_runtime']} "
                 f"rocm={b['rocm']} vulkan={b['vulkan']}")
    r = doc["routing"]
    lines.append(f"  routing  local_cuda usable={r['local_cuda']['usable']} "
                 f"(hardware {r['local_cuda']['hardware']})  "
                 f"local_rocm usable={r['local_rocm']['usable']}")
    if b["cuda_hardware"] and not b["cuda_runtime"]:
        lines.append("  NOTE: NVIDIA card present but no CUDA torch runtime found - "
                     "install a CUDA torch env (isolated G: cuda126-venv or KNIGHT_CUDA_PY) to activate the local_cuda provider.")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    doc = discover()
    if args.write:
        HARDWARE_PATH.parent.mkdir(parents=True, exist_ok=True)
        HARDWARE_PATH.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(json.dumps(doc, indent=2) if args.json else summary(doc))
    if args.write:
        print(f"[gpu] wrote {HARDWARE_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
