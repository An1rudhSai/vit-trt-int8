"""Plots + markdown tables from results/*.json. Rewrites the block between the RESULTS
markers in README.md."""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from common import load_json

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MUTED = "#8a8985"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e6e5e1"


def style(ax, title, xlabel, ylabel, legend_above=False):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=28 if legend_above else 10)
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_2)


def lat(run, batch, key):
    return next(r[key] for r in run["latency"] if r["batch"] == batch)


def all_runs(res):
    runs = dict(res["baseline"]["runs"])
    if "trt_int8" in res:
        runs.update(res["trt_int8"]["runs"])
    return runs


def plot_pareto(runs, out, batch):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, r in runs.items():
        trt = name.startswith("trt")
        x = lat(r, batch, "throughput_img_s")
        ax.scatter(x, r["top1"], s=64, color=SERIES[0] if trt else MUTED, zorder=3,
                   edgecolor="white", linewidth=2)
        ax.annotate(name, (x, r["top1"]), xytext=(6, 4), textcoords="offset points", fontsize=9, color=INK_2)
    style(ax, f"Top-1 vs throughput (batch {batch})", "images / s", "top-1 (%)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_batch_sweep(runs, out):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    names = [n for n in runs if n.startswith("trt")]
    for i, name in enumerate(names):
        bs = [r["batch"] for r in runs[name]["latency"]]
        tp = [r["throughput_img_s"] for r in runs[name]["latency"]]
        ax.plot(bs, tp, color=SERIES[i], linewidth=2, marker="o", markersize=6, label=name)
        ax.annotate(name, (bs[-1], tp[-1]), xytext=(6, 0), textcoords="offset points",
                    fontsize=9, color=INK_2, va="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks(bs, [str(b) for b in bs])
    style(ax, "TensorRT throughput vs batch size", "batch size", "images / s")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_sensitivity(sens, out):
    rows = sens["sensitivity"]
    order = {r["layer"]: i for i, r in enumerate(sorted(rows, key=lambda r: _depth(r["layer"])))}
    rows = sorted(rows, key=lambda r: order[r["layer"]])
    types = sorted({r["type"] for r in rows})
    color = {t: SERIES[i] for i, t in enumerate(types)}

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(range(len(rows)), [r["kl_fp32"] for r in rows], color=[color[r["type"]] for r in rows],
           width=0.8, edgecolor="white", linewidth=1)
    ax.set_xticks(range(len(rows)), [r["layer"].replace("blocks.", "b").replace(".attn", "").replace(".mlp", "")
                                     for r in rows], rotation=90, fontsize=7)
    handles = [Patch(color=color[t], label=t) for t in types]
    ax.legend(handles=handles, frameon=False, ncol=len(types), fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0))
    style(ax, "Per-layer INT8 sensitivity (only that layer quantized)", "", "KL divergence vs FP32", legend_above=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _depth(layer):
    if layer.startswith("patch_embed"):
        return (-1, 0)
    if layer == "head":
        return (99, 0)
    _, blk, *rest = layer.split(".")
    return (int(blk), ["qkv", "proj", "fc1", "fc2"].index(rest[-1]))


def plot_greedy(sens, out, fp16_top1=None):
    g = sens["greedy"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot([r["k"] for r in g], [r["top1"] for r in g], color=SERIES[0], linewidth=2, marker="o", markersize=6)
    ax.axhline(sens["fp32_top1"], color=MUTED, linewidth=1, linestyle="--")
    ax.annotate("FP32", (g[-1]["k"], sens["fp32_top1"]), xytext=(0, 4), textcoords="offset points",
                fontsize=9, color=INK_2, ha="right")
    style(ax, "INT8 top-1 as the most sensitive layers move to FP16 (fake quant)",
          "layers kept in FP16 (k)", "top-1 (%)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def table_runs(runs):
    lines = ["| Config | Top-1 | Δ vs FP32 | Agree w/ FP32 | bs=1 p50 (ms) | bs=32 img/s | bs=64 img/s | Engine MB |",
             "|---|---|---|---|---|---|---|---|"]
    fp32 = runs["pytorch-fp32"]["top1"]
    for name, r in runs.items():
        lines.append("| {} | {:.2f} | {:+.2f} | {} | {:.3f} | {:.0f} | {:.0f} | {} |".format(
            name, r["top1"], r["top1"] - fp32, f"{r['agree_fp32']:.2f}" if "agree_fp32" in r else "-",
            lat(r, 1, "p50_ms"), lat(r, 32, "throughput_img_s"), lat(r, 64, "throughput_img_s"),
            r.get("engine_mb", "-")))
    return "\n".join(lines)


def table_calibration(cal):
    lines = ["| Activation calibration | Top-1 | Agree w/ FP32 | KL vs FP32 |", "|---|---|---|---|"]
    for m, r in cal["methods"].items():
        lines.append(f"| {m}{' (best)' if m == cal['best'] else ''} | {r['top1']:.2f} | "
                     f"{r['agree_fp32']:.2f} | {r['kl_fp32']:.4f} |")
    return "\n".join(lines)


def table_ablation(sens):
    lines = ["| Kept in FP16 | Top-1 | KL vs FP32 |", "|---|---|---|"]
    for r in sens["type_ablation"]:
        lines.append(f"| all `{r['fp_type']}` | {r['top1']:.2f} | {r['kl_fp32']:.4f} |")
    return "\n".join(lines)


def table_profile(prof):
    lines = ["| Engine | Batch | TRT layers | Reformat layers | Kernels / iter | GPU ms / iter | Kernel time share |",
             "|---|---|---|---|---|---|---|"]
    for name, r in prof.items():
        for b, d in r["by_batch"].items():
            k = d["kernels"]
            share = ", ".join(f"{p} {v}%" for p, v in sorted(k["time_share"].items(), key=lambda x: -x[1]))
            lines.append(f"| {name} | {b} | {r['layers']['num_layers']} | {r['layers']['reformat_layers']} | "
                         f"{k['num_kernel_launches']:.0f} | {k['total_ms']:.3f} | {share} |")
    return "\n".join(lines)


def plugin_tables(plug, stock):
    md = []
    worst = max(r["max_abs_err"] for r in plug["correctness"])
    md += [f"Correctness: {len(plug['correctness'])} shape/dtype cases vs `F.layer_norm`, worst max abs error {worst:.1e}.", ""]
    md += ["| dtype | rows × 384 | vtq kernel (µs) | PyTorch (µs) | vtq GB/s | PyTorch GB/s |", "|---|---|---|---|---|---|"]
    mb = plug["microbench"]
    for r in [r for r in mb if r["impl"] == "vtq"]:
        t = next(x for x in mb if x["impl"] == "torch" and x["dtype"] == r["dtype"] and x["rows"] == r["rows"])
        md.append(f"| {r['dtype']} | {r['rows']} | {r['p50_ms'] * 1e3:.1f} | {t['p50_ms'] * 1e3:.1f} | "
                  f"{r['gb_s']} | {t['gb_s']} |")
    e = plug["engine"]["trt-fp16-vtqln"]
    md += ["", "| Engine | Top-1 | " + " | ".join(f"bs={x['batch']} p50 (ms)" for x in e["latency"]) + " |",
           "|---|---|" + "---|" * len(e["latency"])]
    for name, run in [("trt-fp16 (stock LayerNorm)", stock), ("trt-fp16 + VtqLayerNorm plugin", e)]:
        md.append(f"| {name} | {run['top1']:.2f} | " + " | ".join(f"{x['p50_ms']:.3f}" for x in run["latency"]) + " |")
    return md


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--readme", default="README.md")
    args = p.parse_args()
    rdir = Path(args.results)
    plots = rdir / "plots"
    plots.mkdir(parents=True, exist_ok=True)

    res = {k: load_json(rdir / f"{k}.json") for k in ["baseline", "calibration", "sensitivity", "trt_int8", "profile", "plugin"]
           if (rdir / f"{k}.json").exists()}
    if "baseline" not in res:
        raise SystemExit("no results/baseline.json yet")

    env = res["baseline"]["env"]
    md = ["## Results", "", f"Measured on **{env.get('gpu', 'CPU')}**, TensorRT {env.get('tensorrt', '-')}, "
          f"torch {env['torch']}, {res['baseline']['n_eval']} eval images. "
          "Latency excludes host-to-device copies and preprocessing.", ""]

    runs = all_runs(res)
    md += ["### Accuracy and speed", "", table_runs(runs), ""]
    if any(n.startswith("trt") for n in runs):
        plot_pareto(runs, plots / "pareto.png", 32)
        plot_batch_sweep(runs, plots / "batch_sweep.png")
        md += ["![pareto](results/plots/pareto.png)", "", "![batch sweep](results/plots/batch_sweep.png)", ""]
    if "calibration" in res:
        md += ["### Calibration (all layers INT8, fake quant)", "", table_calibration(res["calibration"]), ""]
    if "sensitivity" in res:
        s = res["sensitivity"]
        plot_sensitivity(s, plots / "sensitivity.png")
        plot_greedy(s, plots / "greedy.png")
        top = ", ".join(f"`{r['layer']}`" for r in s["sensitivity"][:5])
        md += ["### Sensitivity", "", f"Most sensitive layers ({s['calib']} calibration): {top}", "",
               "![sensitivity](results/plots/sensitivity.png)", "", "![greedy](results/plots/greedy.png)", "",
               table_ablation(s), ""]
    if "trt_int8" in res:
        md += ["### Fake quant vs real TensorRT INT8", "", "| Config | Fake-quant top-1 | TensorRT top-1 |",
               "|---|---|---|"]
        md += [f"| {n} | {r['fakequant_top1']:.2f} | {r['top1']:.2f} |" for n, r in res["trt_int8"]["runs"].items()]
        md += [""]
    if "profile" in res:
        md += ["### Profile", "", table_profile(res["profile"]), ""]
    if "plugin" in res and "trt-fp16" in runs:
        md += ["### Custom CUDA LayerNorm plugin", ""] + plugin_tables(res["plugin"], runs["trt-fp16"]) + [""]

    readme = Path(args.readme)
    text = readme.read_text()
    block = "<!-- RESULTS:START -->\n" + "\n".join(md) + "\n<!-- RESULTS:END -->"
    readme.write_text(re.sub(r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->", lambda _: block, text, flags=re.S))
    print(f"updated {readme} and {plots}/")


if __name__ == "__main__":
    main()
