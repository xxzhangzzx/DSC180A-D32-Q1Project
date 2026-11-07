#!/usr/bin/env python3
import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CIFAR_WEIGHTS = (0, 1, 1.5, 2, 3, 4)
MNIST_WEIGHTS = (0, 1, 2, 4)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_results(roots):
    def read(relative, lines=False):
        paths = [root / relative for root in roots if (root / relative).is_file()]
        require(paths, f"Missing {relative}")
        contents = [path.read_bytes() for path in paths]
        require(len(set(contents)) == 1, f"Conflicting copies of {relative}")
        if lines:
            return [json.loads(line) for line in contents[0].splitlines() if line.strip()]
        return json.loads(contents[0])

    def loss_log(relative, final_step):
        rows = read(relative, lines=True)
        require([r["step"] for r in rows] == list(range(1, final_step + 1)), f"Incomplete loss log: {relative}")
        require(all(finite(r["loss"]) for r in rows), f"Invalid loss values: {relative}")
        return rows

    data = {"cifar": [], "training": {}}
    for w in CIFAR_WEIGHTS:
        r = read(f"cifar10/sampling/cfg_w{w:g}_n1000.json")
        require(r.get("run_mode") == "checkpoint" and r.get("w") == w and r.get("n_images") == 1000,
                f"Incomplete or non-submission CIFAR setting w={w}")
        require(finite(r.get("accuracy")) and 0 <= r["accuracy"] <= 1 and finite(r.get("fid")) and r["fid"] >= 0,
                f"Invalid CIFAR metrics at w={w}")
        require(w == 0 or (finite(r.get("fid_class")) and r["fid_class"] >= 0), f"Missing class FID at w={w}")
        data["cifar"].append(r)
    for size in (100, 1000):
        base = f"cifar10/training{size}"
        config, complete, evaluation = [read(f"{base}/{name}.json") for name in ("config", "training_complete", "evaluation")]
        require(all(x.get("run_mode") == "checkpoint" for x in (config, complete, evaluation)), f"Non-submission training{size}")
        require(config.get("size") == size and config.get("label_dropout") == .1, f"Wrong training{size} settings")
        require(complete.get("step") == config.get("steps") == evaluation.get("evaluated_snapshot"), f"Incomplete training{size}")
        rows = sorted(evaluation["snapshots"], key=lambda r: r["step"])
        require(len(rows) == config.get("snapshots") and rows and rows[-1]["step"] == config["steps"],
                f"Missing snapshots for training{size}")
        require(len({r["step"] for r in rows}) == len(rows), f"Duplicate snapshot steps for training{size}")
        require(all(r.get("run_mode") == "checkpoint" and r.get("n_images") == 1000 and
                    finite(r.get("fid")) and r["fid"] >= 0 for r in rows), f"Invalid snapshot metrics for training{size}")
        nearest = evaluation["nearest"]
        require(all(finite(nearest.get(k)) and nearest[k] >= 0 for k in ("generated_median", "test_median")) and
                all(isinstance(nearest.get(k), int) and nearest[k] > 0 for k in ("n_generated", "n_test")),
                f"Missing nearest-image measurements for training{size}")
        data["training"][size] = {"loss": loss_log(f"{base}/train.jsonl", config["steps"]),
                                  "snapshots": rows, "nearest": nearest}
    config, status = [read(f"mnist/training_{name}.json") for name in ("config", "status")]
    require(config.get("smoke") is False and config.get("from_scratch") is True and
            config.get("n_training_images") == 60000 and config.get("label_dropout") == .1, "Wrong MNIST training settings")
    require(status.get("smoke") is False and status.get("complete") is True and
            status.get("step") == status.get("planned_steps"), "MNIST training is incomplete")
    candidates = {p.relative_to(root) for root in roots for p in (root / "mnist").glob("eval_step_*/metrics.json")}
    evaluations = [read(path) for path in sorted(candidates)]
    finals = [m for m in evaluations if m.get("protocol", {}).get("generator_step") == status["step"]]
    require(len(finals) == 1, "Expected one MNIST evaluation at the final training step; check the input roots")
    m = finals[0]
    protocol, rows = m["protocol"], m["results"]
    require(m.get("complete") is True and protocol.get("smoke") is False and protocol.get("n_reference") == 10000 and
            protocol.get("n_generated_per_w") == 1000, "MNIST evaluation is incomplete or uses a different protocol")
    require(len(rows) == len(MNIST_WEIGHTS) and {r.get("w") for r in rows} == set(MNIST_WEIGHTS), "Missing MNIST guidance settings")
    require(all(r.get("n") == 1000 and finite(r.get("accuracy")) and 0 <= r["accuracy"] <= 1 and
                finite(r.get("fid_m")) and r["fid_m"] >= 0 for r in rows), "Invalid MNIST measurements")
    m["results"] = sorted(rows, key=lambda r: r["w"])
    data["mnist"] = m
    return data


def make_charts(data, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    import numpy as np
    folder.mkdir(parents=True, exist_ok=True)
    figures = {}

    def finish(fig, name):
        fig.tight_layout()
        path = folder / (name + ".png")
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        figures[name] = path

    if data["cifar"]:
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
        for ax, key, title in zip(axes, ("accuracy", "fid", "fid_class"), ("Label accuracy (%)", "FID", "Mean class FID")):
            rows = [r for r in data["cifar"] if finite(r.get(key))]
            ax.plot([r["w"] for r in rows], [r[key] * (100 if key == "accuracy" else 1) for r in rows], "o-", color="#24566b")
            ax.set(xlabel="Guidance weight", ylabel=title)
            ax.grid(alpha=.18)
        finish(fig, "cifar_metrics")
    if any(r["loss"] or r["snapshots"] for r in data["training"].values()):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.3))
        for size, run in data["training"].items():
            rows = run["loss"]
            if rows:
                n = min(200, len(rows))
                values = np.convolve([r["loss"] for r in rows], np.ones(n) / n, mode="valid")
                axes[0].plot([r["step"] for r in rows][n-1:], values, label=f"{size} training images")
            rows = run["snapshots"]
            if rows:
                axes[1].plot([r["step"] for r in rows], [r["fid"] for r in rows], "o-", label=f"{size} training images")
        axes[0].set(xlabel="Completed update", ylabel="EDM loss (rolling mean)")
        axes[1].set(xlabel="Snapshot update", ylabel="FID")
        for ax in axes:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}k"))
            handles, _ = ax.get_legend_handles_labels()
            if handles:
                ax.legend(frameon=False, fontsize=8)
            ax.grid(alpha=.18)
        finish(fig, "training_metrics")
    if data["mnist"]:
        rows = data["mnist"]["results"]
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
        axes[0].plot([r["w"] for r in rows], [100*r["accuracy"] for r in rows], "o-", color="#24566b")
        axes[0].set(xlabel="Guidance weight", ylabel="Label accuracy (%)", ylim=(0, 105))
        axes[1].plot([r["w"] for r in rows], [r["fid_m"] for r in rows], "o-", color="#24566b")
        axes[1].set(xlabel="Guidance weight", ylabel="FID-M (128-D classifier features)")
        for ax in axes:
            ax.grid(alpha=.18)
        finish(fig, "mnist_metrics")
    return figures


def write_tables(data, folder):
    tables = {
        "cifar_guidance": (["w", "images", "accuracy", "fid", "fid_class"],
            [[r["w"], r["n_images"], r["accuracy"], r["fid"], r.get("fid_class") if r["w"] != 0 else None] for r in data["cifar"]]),
        "training_snapshots": (["training_images", "snapshot_update", "generated_images", "fid"],
            [[size, r["step"], r["n_images"], r["fid"]] for size, run in data["training"].items() for r in run["snapshots"]]),
        "nearest_images": (["training_images", "generated_n", "generated_median", "test_n", "test_median"],
            [[size, run["nearest"]["n_generated"], run["nearest"]["generated_median"], run["nearest"]["n_test"],
              run["nearest"]["test_median"]] for size, run in data["training"].items()]),
        "mnist_guidance": (["w", "images", "accuracy", "fid_m"],
            [[r["w"], r["n"], r["accuracy"], r["fid_m"]] for r in data["mnist"]["results"]]),
    }
    for name, (columns, rows) in tables.items():
        with (folder / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Recreate the report's three charts and four tables from saved results.")
    parser.add_argument("--runs", action="append", type=Path, help="Input root containing cifar10/ or mnist/; repeat for separate runs")
    parser.add_argument("--output", type=Path, default=ROOT / "results/summary")
    args = parser.parse_args()
    try:
        roots = list(dict.fromkeys(p.expanduser().resolve() for p in (args.runs or [ROOT / "results/gpu1", ROOT / "results/gpu2"])))
        require(all(p.is_dir() for p in roots), "An input run directory does not exist")
        data = load_results(roots)
        make_charts(data, args.output)
        write_tables(data, args.output)
        print(f"Saved three charts and four CSV tables to {args.output.resolve()}. CSV accuracy values are fractions.")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"Cannot summarize results: {exc}\n")


if __name__ == "__main__":
    main()
