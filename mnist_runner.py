#!/usr/bin/env python3


from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
EVALUATOR_SHA256 = "05e955d1c14856991785c408f9a818b5d887cdc2c5142d63eac134367f50b7fe"
EVALUATOR_URL = "https://drive.google.com/uc?export=download&id=1RkocEim9ejow8n76WI0LGpNF18K5FxlW"
WEIGHTS = (0.0, 1.0, 2.0, 4.0)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def libraries():

    import numpy as np
    import torch
    sys.path.insert(0, str(ROOT / "vendor"))
    import mnist_guidance_lab as mg
    return np, torch, mg


def select_device(args, torch):
    name = args.device
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Install CUDA-enabled PyTorch and check nvidia-smi.")
    if device.type != "cuda" and not args.smoke and args.command in ("train", "evaluate"):
        raise RuntimeError("Formal runs require CUDA; --smoke enables explicitly non-submission CPU checks.")
    torch.set_num_threads(args.cpu_threads)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if args.amp and not torch.cuda.is_bf16_supported():
            raise RuntimeError("--amp uses bfloat16, which this CUDA device does not support.")
    return device


def seed_everything(seed, np, torch):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synchronize(device, torch):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_folder(args):
    folder = args.work_dir / ("mnist_smoke" if args.smoke else "mnist")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def evaluator_path(args):
    path = args.assets / "evaluator.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_name(path.name + ".download")
        print("Downloading frozen course evaluator", flush=True)
        urllib.request.urlretrieve(EVALUATOR_URL, temporary)
        if sha256(temporary) != EVALUATOR_SHA256:
            temporary.unlink(missing_ok=True)
            raise RuntimeError("Evaluator download SHA-256 mismatch; use assets/evaluator.pt from the course ZIP.")
        temporary.replace(path)
    if sha256(path) != EVALUATOR_SHA256:
        raise RuntimeError("Course evaluator SHA-256 mismatch. Restore the supplied evaluator.pt.")
    return path


def mnist_dataset(args, train):
    from torchvision.datasets import MNIST
    return MNIST(root=str(args.data_dir), train=train, download=True)


def prepare(args):
    train = mnist_dataset(args, True)
    test = mnist_dataset(args, False)
    evaluator = evaluator_path(args)
    print(json.dumps({"train_images": len(train), "test_images": len(test),
                      "evaluator": str(evaluator), "evaluator_sha256": sha256(evaluator)}, indent=2))


def environment(torch, device):
    return {"python": platform.python_version(), "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda, "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "tf32_enabled": bool(torch.backends.cuda.matmul.allow_tf32) if device.type == "cuda" else False}


def amp_context(args, device, torch):
    return (torch.autocast("cuda", dtype=torch.bfloat16)
            if args.amp and device.type == "cuda" else contextlib.nullcontext())


def clean_loss(net, images, labels, args, device, torch, mg):
    t = torch.rand(len(images), device=device)
    alpha, sigma = mg.alpha_sigma(t)
    noisy = alpha[:, None, None, None] * images + sigma[:, None, None, None] * torch.randn_like(images)
    hidden = labels.clone()
    hidden[torch.rand(len(labels), device=device) < 0.1] = 10
    with amp_context(args, device, torch):
        predicted = net(noisy, t, hidden)
        loss = (predicted.float() - images).square().mean()
    return loss


def checkpoint_save(path, payload, torch):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def train(args):
    np, torch, mg = libraries()
    device = select_device(args, torch)
    seed_everything(args.seed, np, torch)
    folder = run_folder(args)
    dataset = mnist_dataset(args, True)
    images = dataset.data.unsqueeze(1).to(device=device, dtype=torch.float32).div_(127.5).sub_(1)
    labels = dataset.targets.to(device=device)
    if args.smoke:
        images, labels = images[:1000], labels[:1000]
    n = len(images)
    steps_per_epoch = math.ceil(n / args.batch_size)
    total_steps = args.train_steps or args.epochs * steps_per_epoch
    if args.smoke:
        total_steps = min(total_steps, 20)
    config = {"dataset": "MNIST", "training_split": "train", "n_training_images": n,
              "from_scratch": True, "architecture": "course UNet", "ch": args.ch,
              "label_dropout": 0.1, "null_label": 10, "batch_size": args.batch_size,
              "planned_steps": total_steps, "planned_epochs": args.epochs if args.train_steps is None and not args.smoke else None,
              "requested_epochs_argument": args.epochs, "train_steps_override": args.train_steps,
              "planned_epoch_equivalents": ((total_steps // steps_per_epoch) * n +
                    min((total_steps % steps_per_epoch) * args.batch_size, n)) / n,
              "optimizer": "AdamW", "lr": args.lr, "betas": [0.9, 0.999], "weight_decay": 0.01,
              "loss": "uniform-time clean-image MSE on cosine path", "ema_decay": args.ema,
              "seed": args.seed, "amp_bfloat16": args.amp, "smoke": args.smoke,
              "source": "course guidance_mnist.ipynb; Oct_28_assignment.pdf"}
    net = mg.UNet(ch=args.ch).to(device)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01)
    shuffle = torch.Generator(device="cpu").manual_seed(args.seed + 17)
    order, cursor, epoch, start_step, seen = None, 0, 0, 0, 0
    elapsed_prior = 0.0
    latest = folder / "latest.pt"
    resume_path = args.resume or (latest if latest.exists() else None)
    if resume_path:
        state = torch.load(resume_path, map_location="cpu", weights_only=True)
        for key in ("n_training_images", "ch", "batch_size", "lr", "seed", "amp_bfloat16", "smoke", "ema_decay"):
            if state["config"][key] != config[key]:
                raise ValueError(f"Resume configuration differs at {key}: {state['config'][key]} != {config[key]}")
        net.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        order, cursor, epoch = state["order"], state["cursor"], state["epoch"]
        start_step, seen = state["step"], state["images_seen"]
        elapsed_prior = state.get("training_seconds", 0.0)
        shuffle.set_state(state["shuffle_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and state.get("cuda_rng"):
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        print(f"Resuming step {start_step}, {seen} images seen", flush=True)
    atomic_json(folder / "training_config.json", {**config, "environment": environment(torch, device)})
    history_path = folder / "loss.jsonl"
    if history_path.exists():

        retained = [line for line in history_path.read_text().splitlines()
                    if json.loads(line)["step"] <= start_step]
        history_path.write_text("".join(line + "\n" for line in retained))
    snapshot_steps = set(int(v) for v in np.linspace(1, total_steps, args.snapshots + 1)[1:])
    snapshot_steps.add(total_steps)
    synchronize(device, torch)
    began = time.monotonic()
    net.train()

    def state_payload(step):
        synchronize(device, torch)
        return {"format_version": 1, "config": config, "step": step, "images_seen": seen,
                "epoch": epoch, "cursor": cursor, "order": order,
                "model": net.state_dict(), "ema": ema.state_dict(), "optimizer": opt.state_dict(),
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                "shuffle_rng": shuffle.get_state(), "training_seconds": elapsed_prior + time.monotonic() - began}

    for step in range(start_step + 1, total_steps + 1):
        if order is None or cursor >= n:
            order = torch.randperm(n, generator=shuffle)
            cursor = 0
            epoch += 1
        idx = order[cursor:cursor + args.batch_size].to(device)
        batch_images, batch_labels = images[idx], labels[idx]
        opt.zero_grad(set_to_none=True)
        loss = clean_loss(net, batch_images, batch_labels, args, device, torch, mg)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}")
        loss.backward()
        opt.step()
        with torch.no_grad():
            decay = min(args.ema, (1 + step) / (10 + step))
            for ep, p in zip(ema.parameters(), net.parameters()):
                ep.lerp_(p, 1 - decay)
            for eb, b in zip(ema.buffers(), net.buffers()):
                eb.copy_(b)
        cursor += len(idx)
        seen += len(idx)
        record = {"step": step, "epoch": epoch, "images_seen": seen, "loss": float(loss.detach()),
                  "elapsed_seconds": elapsed_prior + time.monotonic() - began}
        with history_path.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        if step % 100 == 0 or step == 1:
            synchronize(device, torch)
            elapsed = time.monotonic() - began
            rate = (step - start_step) / max(elapsed, 1e-6)
            print(f"step={step}/{total_steps} loss={record['loss']:.5f} "
                  f"updates/s={rate:.2f} training_remaining_min={(total_steps-step)/rate/60:.1f}", flush=True)
        if step % args.save_every == 0 or step in snapshot_steps:
            payload = state_payload(step)
            checkpoint_save(latest, payload, torch)
            if step in snapshot_steps:
                checkpoint_save(folder / "snapshots" / f"step_{step:06d}.pt",
                                {k: payload[k] for k in ("format_version", "config", "step", "images_seen", "ema", "training_seconds")}, torch)
            atomic_json(folder / "training_status.json", {"step": step, "planned_steps": total_steps,
                        "images_seen": seen, "epoch_equivalents": seen / n, "smoke": args.smoke,
                        "complete": step >= total_steps, "training_seconds": payload["training_seconds"]})
    if start_step >= total_steps:
        print(f"Checkpoint already has {start_step} steps; requested total is {total_steps}.")
    plot_loss(folder)
    print(f"Training saved to {latest}. Run evaluate to obtain measured results.", flush=True)


def load_evaluator(args, device, torch, mg):
    model = mg.Evaluator().to(device)
    state = torch.load(evaluator_path(args), map_location="cpu", weights_only=True)
    model.load_state_dict(state["state"])
    return model.eval().requires_grad_(False)


def classify_features(evaluator, images, device, batch, torch):
    features, predicted = [], []
    with torch.inference_mode():
        for start in range(0, len(images), batch):
            logits, feat = evaluator(images[start:start + batch].to(device))
            features.append(feat.float().cpu())
            predicted.append(logits.argmax(1).cpu())
    return torch.cat(features).numpy(), torch.cat(predicted).numpy()


def evaluate(args):
    np, torch, mg = libraries()
    from metrics import GaussianReference, gaussian
    device = select_device(args, torch)
    folder = run_folder(args)
    checkpoint = args.checkpoint or folder / "latest.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Train a generator first; checkpoint missing: {checkpoint}")
    checkpoint_bytes = checkpoint.read_bytes()
    checkpoint_digest = hashlib.sha256(checkpoint_bytes).hexdigest()
    ck = torch.load(io.BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
    del checkpoint_bytes
    if bool(ck["config"].get("smoke")) != args.smoke:
        raise ValueError("Smoke/formal evaluation mismatch: use the matching --smoke setting.")
    net = mg.UNet(ch=ck["config"]["ch"]).to(device)
    net.load_state_dict(ck["ema"])
    net.eval().requires_grad_(False)
    evaluator = load_evaluator(args, device, torch, mg)
    n = min(args.n_eval, 40) if args.smoke else args.n_eval
    if n % 10 or n < 10:
        raise ValueError("n-eval must be a positive multiple of 10 for balanced labels")
    if not args.smoke and n < 1000:
        raise ValueError("Formal evaluation uses at least 1,000 images per w; use --smoke for quick checks.")
    signature = {"generator_sha256": checkpoint_digest, "generator_step": ck["step"],
                 "generator_images_seen": ck["images_seen"], "evaluator_sha256": EVALUATOR_SHA256,
                 "n_generated_per_w": n, "seed": args.seed, "sampling_steps": args.steps,
                 "sampler": "course DDIM eta=0", "weights": list(WEIGHTS),
                 "feature_space": "course frozen MNIST classifier 128-D ReLU features",
                 "reference": "MNIST test", "n_reference": 100 if args.smoke else 10000,
                 "smoke": args.smoke}
    out = folder / f"eval_step_{ck['step']:06d}_n{n}_seed{args.seed}_steps{args.steps}"
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "protocol.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) != signature:
        raise ValueError(f"Cached evaluation has different protocol; choose another output or seed: {out}")
    atomic_json(meta_path, signature)
    ref_path = folder / f"test_features_n{signature['n_reference']}_{EVALUATOR_SHA256[:8]}.npz"
    if ref_path.exists():
        ref = np.load(ref_path)
        reference_features, real_labels, real_predictions = ref["features"], ref["labels"], ref["predictions"]
    else:
        test = mnist_dataset(args, False)
        real = test.data[:signature["n_reference"]].unsqueeze(1).float().div_(127.5).sub_(1)
        real_labels = test.targets[:len(real)].numpy()
        reference_features, real_predictions = classify_features(evaluator, real, device, args.eval_batch, torch)
        tmp_ref = ref_path.with_name(ref_path.stem + ".tmp.npz")
        np.savez_compressed(tmp_ref, features=reference_features, labels=real_labels, predictions=real_predictions)
        tmp_ref.replace(ref_path)
    reference = GaussianReference(*gaussian(reference_features))
    reference_accuracy = float((real_predictions == real_labels).mean())
    requested = torch.arange(n, dtype=torch.long) % 10
    rows, results = {}, []
    for w in WEIGHTS:
        cache = out / f"samples_w{w:g}.npz"
        started = time.monotonic()
        if cache.exists():
            saved = np.load(cache)
            images = torch.from_numpy(saved["images"])
            features, predicted = saved["features"], saved["predictions"]
            nfe = int(saved["nfe"])
        else:
            images, nfe = mg.sample(net, n, requested, device, steps=args.steps, w=w,
                                    eta=0, order="ddim", seed=args.seed, batch=args.eval_batch)
            features, predicted = classify_features(evaluator, images, device, args.eval_batch, torch)
            tmp = cache.with_name(cache.stem + ".tmp.npz")
            np.savez_compressed(tmp, images=images.numpy(), labels=requested.numpy(),
                                features=features, predictions=predicted, nfe=nfe)
            tmp.replace(cache)
        accuracy = float((predicted == requested.numpy()).mean())
        fid = float(reference.fid(features))
        spread = float(np.mean([images[requested == c].var(dim=0, unbiased=False).mean().item() for c in range(10)]))
        row = {"w": w, "n": n, "accuracy": accuracy, "fid_m": fid, "pixel_spread": spread,
               "network_evaluations_per_image": nfe}
        results.append(row)
        rows[f"w={w:g}"] = images[:10]
        save_grid({f"w={w:g}, accuracy={accuracy:.1%}": images[:10]}, out / f"grid_w{w:g}.png", smoke=args.smoke)
        atomic_json(out / "metrics.json", {"protocol": signature, "real_test_classifier_accuracy": reference_accuracy,
                                          "results": results, "complete": len(results) == len(WEIGHTS)})
        print(f"w={w:g} n={n} accuracy={accuracy:.3%} FID-M={fid:.4f} elapsed={time.monotonic()-started:.1f}s", flush=True)
    save_grid(rows, out / "cfg_grid.png", smoke=args.smoke)
    plot_evaluation(out)
    print(f"Evaluation saved to {out}", flush=True)


def plotting():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def save_grid(rows, path, smoke=False):
    plt = plotting()
    count = min(10, min(len(x) for x in rows.values()))
    fig, axes = plt.subplots(len(rows), count, figsize=(1.15 * count, 1.5 * len(rows)), squeeze=False)
    for r, (name, images) in enumerate(rows.items()):
        for c in range(count):
            axes[r, c].imshow(images[c, 0].cpu().numpy(), cmap="gray", vmin=-1, vmax=1)
            axes[r, c].set_axis_off()
            if r == 0:
                axes[r, c].set_title(f"request {c}", fontsize=9)
        axes[r, 0].text(-0.15, 0.5, name, transform=axes[r, 0].transAxes,
                        va="center", ha="right", fontsize=10)
    fig.suptitle(("SMOKE CHECK - NOT SUBMISSION\n" if smoke else "") +
                 "MNIST CFG: same starting noise in each column", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_loss(folder):
    import numpy as np
    path = folder / "loss.jsonl"
    if not path.exists() or not path.stat().st_size:
        return
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    plt = plotting()
    steps, loss = np.array([r["step"] for r in records]), np.array([r["loss"] for r in records])
    window = min(100, len(loss))
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(steps, loss, alpha=.2, linewidth=.5, label="Per update")
    ax.plot(steps[window-1:], np.convolve(loss, np.ones(window)/window, mode="valid"),
            label=f"{window}-update mean")
    config_path = folder / "training_config.json"
    is_smoke = config_path.exists() and json.loads(config_path.read_text()).get("smoke", False)
    ax.set(xlabel="Training update", ylabel="Clean-image MSE",
           title=("SMOKE CHECK - NOT SUBMISSION\n" if is_smoke else "") + "MNIST: training from scratch")
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "training_loss.png", dpi=160)
    plt.close(fig)


def plot_evaluation(out):
    payload = json.loads((out / "metrics.json").read_text())
    rows = payload["results"]
    if not rows:
        return
    plt = plotting()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    weights = [r["w"] for r in rows]
    axes[0].plot(weights, [100 * r["accuracy"] for r in rows], marker="o")
    axes[0].set(xlabel="Guidance weight w", ylabel="Requested-label accuracy (%)", ylim=(0, 105))
    axes[1].plot(weights, [r["fid_m"] for r in rows], marker="o")
    axes[1].set(xlabel="Guidance weight w", ylabel="FID-M (128-D classifier features)")
    fig.suptitle(("SMOKE CHECK - NOT SUBMISSION\n" if payload["protocol"].get("smoke") else "") +
                 f"MNIST CFG: {payload['protocol']['n_generated_per_w']} images per setting")
    fig.tight_layout()
    fig.savefig(out / "metrics.png", dpi=160)
    plt.close(fig)
    import csv
    with (out / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figures(args):
    np, torch, mg = libraries()
    folder = run_folder(args)
    plot_loss(folder)
    for out in sorted(folder.glob("eval_step_*")):
        if (out / "metrics.json").exists():
            plot_evaluation(out)
            rows = {}
            for w in WEIGHTS:
                cache = out / f"samples_w{w:g}.npz"
                if cache.exists():
                    rows[f"w={w:g}"] = torch.from_numpy(np.load(cache)["images"][:10])
            if rows:
                save_grid(rows, out / "cfg_grid.png", smoke=args.smoke)
    print(f"Refreshed figures under {folder}")


def benchmark(args):
    np, torch, mg = libraries()
    from metrics import GaussianReference, gaussian
    device = select_device(args, torch)
    seed_everything(args.seed, np, torch)
    net = mg.UNet(ch=args.ch).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr)
    images = torch.rand(args.batch_size, 1, 28, 28, device=device) * 2 - 1
    labels = torch.arange(args.batch_size, device=device) % 10
    for _ in range(5):
        optimizer.zero_grad(set_to_none=True)
        clean_loss(net, images, labels, args, device, torch, mg).backward()
        optimizer.step()
    synchronize(device, torch)
    start = time.monotonic()
    for _ in range(args.benchmark_steps):
        optimizer.zero_grad(set_to_none=True)
        clean_loss(net, images, labels, args, device, torch, mg).backward()
        optimizer.step()
    synchronize(device, torch)
    seconds_per_update = (time.monotonic()-start) / args.benchmark_steps
    net.eval().requires_grad_(False)
    sample_n = min(100, args.eval_batch)
    synchronize(device, torch)
    start = time.monotonic()
    mg.sample(net, sample_n, torch.arange(sample_n)%10, device,
              steps=args.steps, w=2, seed=args.seed, batch=args.eval_batch)
    synchronize(device, torch)
    sample_seconds = time.monotonic()-start
    rng = np.random.default_rng(args.seed)
    ref = GaussianReference(*gaussian(rng.normal(size=(10000, 128))))
    start = time.monotonic()
    ref.fid(rng.normal(size=(1000, 128)))
    fid_seconds = time.monotonic()-start
    result = {"synthetic_benchmark_not_experimental_results": True, "environment": environment(torch, device),
              "model_parameters": sum(p.numel() for p in net.parameters()), "ch": args.ch,
              "batch_size": args.batch_size, "seconds_per_training_update": seconds_per_update,
              "estimated_training_hours_10_epochs_excluding_io": seconds_per_update * math.ceil(60000/args.batch_size)*10/3600,
              "sampling_w2_images": sample_n, "sampling_w2_seconds": sample_seconds,
              "estimated_w2_seconds_per_1000": sample_seconds*1000/sample_n,
              "fid_m_seconds_after_features": fid_seconds, "amp_bfloat16": args.amp}
    atomic_json(run_folder(args) / "benchmark.json", result)
    print(json.dumps(result, indent=2))


def self_check(args):
    np, torch, mg = libraries()
    from metrics import fid_from_features, gaussian
    torch.set_num_threads(min(args.cpu_threads, 2))
    torch.manual_seed(0)
    model = mg.UNet(ch=8)
    x, t, labels = torch.randn(2, 1, 28, 28), torch.tensor([0.2, 0.8]), torch.tensor([3, 10])
    y = model(x, t, labels)
    assert y.shape == x.shape and torch.isfinite(y).all()
    y.square().mean().backward()
    model.eval()
    images, nfe = mg.sample(model, 2, torch.tensor([0, 1]), "cpu", steps=2, w=2, batch=2)
    assert images.shape == x.shape and torch.isfinite(images).all() and nfe == 4
    evaluator = mg.Evaluator().eval()
    logits, features = evaluator(images)
    assert logits.shape == (2, 10) and features.shape == (2, 128)
    rng = np.random.default_rng(0)
    features = rng.normal(size=(40, 128))
    score = fid_from_features(features, *gaussian(features))
    assert abs(score) < 1e-6, score
    print("PASS: synthetic forward/backward, paired CFG sampler, classifier shapes, identical-feature FID-M. No scientific results produced.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["prepare", "benchmark", "train", "evaluate", "figures", "self-check"])
    parser.add_argument("--work-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--assets", type=Path, default=ROOT / "assets")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="Reduced non-submission checks, isolated under mnist_smoke")
    parser.add_argument("--ch", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--train-steps", type=int, help="Explicit total updates; overrides epochs and is recorded")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--ema", type=float, default=.999)
    parser.add_argument("--amp", action="store_true", help="Train with bfloat16 autocast; recorded as a protocol choice")
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--snapshots", type=int, default=5)
    parser.add_argument("--resume", type=Path, help="Own trusted training state; latest.pt resumes automatically")
    parser.add_argument("--checkpoint", type=Path, help="Own trained generator or EMA snapshot to evaluate")
    parser.add_argument("--n-eval", type=int, default=1000)
    parser.add_argument("--eval-batch", type=int, default=64)
    parser.add_argument("--steps", type=int, default=16, help="Course sampler steps")
    parser.add_argument("--benchmark-steps", type=int, default=100)
    args = parser.parse_args()
    for field in ("batch_size", "epochs", "save_every", "snapshots", "n_eval", "eval_batch", "steps", "benchmark_steps", "cpu_threads"):
        if getattr(args, field) <= 0:
            parser.error(f"--{field.replace('_','-')} must be positive")
    if args.train_steps is not None and args.train_steps <= 0:
        parser.error("--train-steps must be positive")
    if args.ch <= 0 or args.ch % 8:
        parser.error("--ch must be a positive multiple of 8")
    if not 0 <= args.ema < 1 or args.lr <= 0:
        parser.error("Require 0 <= ema < 1 and lr > 0")
    {"prepare": prepare, "benchmark": benchmark, "train": train, "evaluate": evaluate,
     "figures": figures, "self-check": self_check}[args.command](args)


if __name__ == "__main__":
    main()
