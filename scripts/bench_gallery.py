"""Build galleries, rankings and charts from a bench results.json.

Reads the results.json written by bench_image_models.py (on ALONSO), copies it
locally, and produces:
  gallery.html        side-by-side per-category gallery, model rows
  rankings.md         per-model aggregates + category winners
  chart_time.png     generation time per model (bar)
  chart_vram.png     peak VRAM per model (bar)

Usage:
  python scripts/bench_gallery.py --results bench_results.json --images-dir bench --out outputs/bench_report
"""
import argparse
import json
import shutil
from pathlib import Path

from PIL import Image, ImageDraw

CATEGORIES = ["gothic_horror", "dark_fantasy", "architecture", "environment",
              "creature", "character_concept"]


def bar_chart(title: str, values: dict, out: Path, unit: str) -> None:
    W, H = 900, 60 + 40 * len(values)
    im = Image.new("RGB", (W, H), (18, 18, 22))
    d = ImageDraw.Draw(im)
    d.text((16, 12), title, fill=(235, 235, 235))
    mx = max(values.values()) if values else 1
    for i, (name, v) in enumerate(sorted(values.items(), key=lambda kv: -kv[1])):
        y = 40 + i * 40
        w = int((W - 260) * v / mx)
        d.rectangle([180, y, 180 + w, y + 24], fill=(90, 160, 235))
        d.text((16, y + 5), name[:28], fill=(220, 220, 220))
        d.text((180 + w + 8, y + 5), f"{v:.1f}{unit}", fill=(220, 220, 220))
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--images-dir", required=True, help="dir with the generated pngs")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = json.loads(Path(args.results).read_text(encoding="utf-8"))
    rows = [r for r in rows if r.get("prompt_id") != "evolve_ladder"]
    img_dir = Path(args.images_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(exist_ok=True)

    models = sorted({r["model"] for r in rows})
    by_prompt = {}
    agg = {m: {"sec": [], "vram": [], "ram": []} for m in models}
    for r in rows:
        by_prompt.setdefault(r["prompt_id"], {})[r["model"]] = r
        agg[r["model"]]["sec"].append(r["sec"])
        agg[r["model"]]["vram"].append(r.get("peak_allocated_gb") or 0)
        if r.get("ram_gb"):
            agg[r["model"]]["ram"].append(r["ram_gb"])

    for r in rows:
        src = Path(r["file"])
        rel = Path("images") / src.name
        if src.exists() and not (out / rel).exists():
            shutil.copy2(src, out / rel)
        r["rel"] = str(rel).replace("\\", "/")

    html = ["<html><body style='background:#111;color:#ddd;font-family:sans-serif'>",
            "<h1>KNIGHT image model benchmark</h1>"]
    html.append("<table border=1 cellpadding=6 style='border-collapse:collapse'>")
    html.append("<tr><th>category</th>" + "".join(f"<th>{m}</th>" for m in models) + "</tr>")
    for cat in CATEGORIES:
        if cat not in by_prompt:
            continue
        html.append(f"<tr><td>{cat}</td>")
        for m in models:
            r = by_prompt[cat].get(m)
            if r:
                html.append(f"<td><img src='{r['rel']}' style='height:300px'/><br>"
                            f"{r['sec']}s {r.get('peak_allocated_gb')}GB</td>")
            else:
                html.append("<td>-</td>")
        html.append("</tr>")
    html.append("</table></body></html>")
    (out / "gallery.html").write_text("\n".join(html), encoding="utf-8")

    lines = ["# Model benchmark (ALONSO RTX 2060, 832x1216)", "",
             "| model | runs | mean_s | mean_VRAM_GB | mean_RAM_GB |", "|---|---|---|---|---|"]
    mean = {}
    for m in models:
        a = agg[m]
        ms = sum(a["sec"]) / len(a["sec"])
        mv = sum(a["vram"]) / len(a["vram"])
        mr = (sum(a["ram"]) / len(a["ram"])) if a["ram"] else 0
        mean[m] = {"sec": ms, "vram": mv, "ram": mr}
        lines.append(f"| {m} | {len(a['sec'])} | {ms:.1f} | {mv:.2f} | {mr:.1f} |")
    lines += ["", "## Category winners (fastest)", ""]
    for cat in CATEGORIES:
        if cat in by_prompt:
            best = min(by_prompt[cat].values(), key=lambda r: r["sec"])
            lines.append(f"- {cat}: **{best['model']}** ({best['sec']}s)")
    (out / "rankings.md").write_text("\n".join(lines), encoding="utf-8")

    bar_chart("mean generation time (s)", {m: mean[m]["sec"] for m in models},
              out / "chart_time.png", "s")
    bar_chart("mean peak VRAM (GB)", {m: mean[m]["vram"] for m in models},
              out / "chart_vram.png", "GB")
    print(f"[gallery] {out}\\gallery.html + rankings.md + charts")


if __name__ == "__main__":
    main()
