"""Batch size x learning-rate schedule experiment (branch: scabi_testruns).

Same model (FiveHeadCNN), data split, seeds, and metrics as the baseline.
Only the training settings change:

    batch size:     16, 32, 64
    learning rate:  flat 1e-3 (the baseline's), or cosine decay starting at
                    3e-4, 1e-3, or 3e-3 and falling to 0 by the last epoch

That is 12 setups x 3 seeds = 36 runs. Batch 64 + flat 1e-3 is the baseline
itself, rerun on this machine so the comparison is like for like. Afterwards,
cosine from 1e-4 was added to check below 3e-4; it was run at batch 64 only:

    python lr_batch_experiments.py --setup bs64_cosine_1e-4

Usage (from the repo folder, with the virtual environment active):

    python lr_batch_experiments.py                     # all 36 runs, 100 epochs
    python lr_batch_experiments.py --epochs 50         # same grid at 50 epochs
    python lr_batch_experiments.py --batch 16          # only the batch 16 setups
    python lr_batch_experiments.py --setup bs64_flat_1e-3
    python lr_batch_experiments.py --summary           # reprint saved results, no training

Every finished run is saved straight away to
results/scabi_lr_batch/epochs<N>/runs.json, so rerunning the same command
skips finished runs and continues where it stopped. After training, the
script writes summary.txt, summary.md, heatmap.png and curves.png there too.
"""

import argparse
import json
import os
import time
import warnings
from pathlib import Path

# Needed for repeatable results on the GPU; must be set before CUDA starts.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

import captcha
from captcha import FiveHeadCNN, evaluate, get_device, load_data, loss_fn, set_seed

SEEDS = [0, 1, 2]
BATCH_SIZES = [64, 32, 16]                      # 64 first, so the baseline finishes first
# cosine 1e-4 was added after the first grid, to check whether a learning rate
# below 3e-4 is better still (only batch 64 was run with it).
SCHEDULES = [("flat", 1e-3), ("cosine", 1e-4), ("cosine", 3e-4), ("cosine", 1e-3), ("cosine", 3e-3)]
BASELINE = "bs64_flat_1e-3"
RESULTS_ROOT = Path(__file__).parent / "results" / "scabi_lr_batch"


# ---------------------------------------------------------------------------
# Setups
# ---------------------------------------------------------------------------

def lr_text(lr):
    """3e-4 -> '3e-4' (instead of Python's '3e-04')."""
    return f"{lr:.0e}".replace("e-0", "e-")


def setup_name(batch, schedule, lr):
    return f"bs{batch}_{schedule}_{lr_text(lr)}"


def describe(batch, schedule, lr):
    if schedule == "flat":
        text = f"Batch {batch}, flat LR {lr_text(lr)}"
    else:
        text = f"Batch {batch}, cosine LR from {lr_text(lr)}"
    return text + (" (baseline)" if setup_name(batch, schedule, lr) == BASELINE else "")


def all_setups():
    return [{"name": setup_name(b, s, lr), "batch": b, "schedule": s, "lr": lr}
            for b in BATCH_SIZES for s, lr in SCHEDULES]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def use_local_dataset():
    """captcha.load_data asks Kaggle for the newest dataset version on every
    call, so a Wi-Fi blip in the middle of the grid crashes the run. Check with
    Kaggle once here (falling back to the copy already on disk if offline),
    then hand every later load_data call that same local folder."""
    handle = "fournierp/captcha-version-2-images"
    download = captcha.kagglehub.dataset_download
    try:
        path = download(handle, output_dir=str(captcha.DATA_DIR))
    except Exception as error:
        if not (captcha.DATA_DIR / "samples").is_dir():
            raise SystemExit(f"Could not reach Kaggle and there is no local copy in {captcha.DATA_DIR}: {error}")
        print(f"Could not reach Kaggle ({type(error).__name__}); using the local copy in {captcha.DATA_DIR}")
        path = str(captcha.DATA_DIR)
    captcha.kagglehub.dataset_download = lambda *args, **kwargs: path


def make_deterministic():
    """Ask PyTorch for repeatable GPU results, so rerunning a setup gives the same numbers."""
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    warnings.filterwarnings("ignore", message=".*deterministic.*")


def train_one(setup, seed, epochs, device, verbose=False):
    """Train one setup with one seed. Same steps, in the same order, as the
    baseline notebook; the only additions are the batch size and the scheduler."""
    set_seed(seed)
    train_loader, val_loader, _, _ = load_data(batch_size=setup["batch"], seed=seed)
    model = FiveHeadCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=setup["lr"])
    scheduler = None
    if setup["schedule"] == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {key: [] for key in ["lr", "train_loss", "train_char_acc", "train_captcha_acc",
                                   "val_loss", "val_char_acc", "val_captcha_acc", "val_position_acc"]}
    for epoch in range(1, epochs + 1):
        history["lr"].append(optimizer.param_groups[0]["lr"])
        model.train()
        for X, y in train_loader:
            X, y = X.to(device), y.to(device).long()
            optimizer.zero_grad()
            loss = loss_fn(model(X), y)
            loss.backward()
            optimizer.step()
        if scheduler is not None:
            scheduler.step()

        train_metrics = evaluate(model, train_loader, device)
        val_metrics = evaluate(model, val_loader, device)
        for name in ["loss", "char_acc", "captcha_acc"]:
            history[f"train_{name}"].append(train_metrics[name])
            history[f"val_{name}"].append(val_metrics[name])
        history["val_position_acc"].append(val_metrics["position_acc"])

        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(f"    epoch {epoch:3d} | lr {history['lr'][-1]:.2e} | train loss {train_metrics['loss']:.3f} | "
                  f"val loss {val_metrics['loss']:.3f} | val char acc {val_metrics['char_acc']:.3f} | "
                  f"val captcha acc {val_metrics['captcha_acc']:.3f}")
    return history


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------

def load_runs(path):
    return json.loads(path.read_text()) if path.exists() else {}


def save_runs(runs, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(runs))
    tmp.replace(path)          # replace in one step, so a crash never leaves a half-written file


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def seed_results(history, upto=None):
    """Final and best numbers for one run, optionally looking only at the first `upto` epochs."""
    h = {k: v[:upto] for k, v in history.items()}
    best = int(np.argmax(h["val_captcha_acc"]))
    return {
        "final_char": h["val_char_acc"][-1],
        "final_captcha": h["val_captcha_acc"][-1],
        "best_captcha": h["val_captcha_acc"][best],
        "best_epoch": best + 1,
        "gap": h["train_char_acc"][-1] - h["val_char_acc"][-1],
        "position": h["val_position_acc"][-1],
    }


def setup_results(runs, setup, upto=None):
    """{seed: results} for the seeds of this setup that have finished."""
    return {seed: seed_results(runs[f"{setup['name']}/seed{seed}"]["history"], upto)
            for seed in SEEDS if f"{setup['name']}/seed{seed}" in runs}


def mean_std(values):
    return float(np.mean(values)), float(np.std(values))


def text_block(title, results):
    """The same layout as the baseline notebook's results printout."""
    lines = [title]
    for seed, r in results.items():
        lines.append(f"seed {seed}: final char acc {r['final_char']:.3f} | final captcha acc {r['final_captcha']:.3f} | "
                     f"best captcha acc {r['best_captcha']:.3f} (epoch {r['best_epoch']})")
    if len(results) < len(SEEDS):
        lines.append(f"(only {len(results)} of {len(SEEDS)} seeds finished so far)")
    fc = mean_std([r["final_char"] for r in results.values()])
    fca = mean_std([r["final_captcha"] for r in results.values()])
    bca = mean_std([r["best_captcha"] for r in results.values()])
    lines.append(f"MEAN:   final char acc {fc[0]:.3f} ± {fc[1]:.3f} | final captcha acc {fca[0]:.3f} ± {fca[1]:.3f} | "
                 f"best captcha acc {bca[0]:.3f} ± {bca[1]:.3f}")
    lines.append(f"Train minus validation char accuracy: {np.mean([r['gap'] for r in results.values()]):.3f}")
    return "\n".join(lines)


def write_summary(runs, out_dir, epochs):
    done = [(s, setup_results(runs, s)) for s in all_setups()]
    done = [(s, r) for s, r in done if r]
    if not done:
        print("No finished runs yet.")
        return

    # --- summary.txt: one block per setup, like the baseline printout ---
    blocks = [f"Batch size x learning-rate schedule | {epochs} epochs | validation set | seeds {SEEDS}\n"]
    blocks += [text_block(describe(s["batch"], s["schedule"], s["lr"]), r) for s, r in done]

    # 50-epoch snapshot of the flat setups: with a flat learning rate, the first
    # 50 epochs of a longer run are exactly a 50-epoch run.
    if epochs > 50:
        flat = [(s, setup_results(runs, s, upto=50)) for s, _ in done if s["schedule"] == "flat"]
        if flat:
            blocks.append("=" * 80 + "\nFlat-LR setups at epoch 50 (same runs, cut at epoch 50)\n")
            blocks += [text_block(describe(s["batch"], s["schedule"], s["lr"]) + " @ 50 epochs", r) for s, r in flat]
    summary_text = "\n\n".join(blocks)
    (out_dir / "summary.txt").write_text(summary_text + "\n", encoding="utf-8")
    print("\n" + summary_text)

    # --- summary.md: one comparison table, best first ---
    base = setup_results(runs, {"name": BASELINE})
    base_best = np.mean([r["best_captcha"] for r in base.values()]) if base else None
    rows = []
    for s, r in done:
        bca = mean_std([x["best_captcha"] for x in r.values()])
        rows.append((bca[0], s, r, bca))
    rows.sort(key=lambda row: -row[0])

    md = [f"# Batch size x learning-rate schedule ({epochs} epochs)", "",
          "Validation set, mean ± std over seeds 0, 1, 2. Sorted by best whole-CAPTCHA accuracy.",
          "Best = highest validation whole-CAPTCHA accuracy at any epoch. Gap = train minus validation char accuracy at the end.",
          "",
          "| Setup | Final char acc | Final captcha acc | Best captcha acc | vs baseline | Best epoch (mean) | Gap | Seed 2 best captcha | Seeds |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, s, r, bca in rows:
        fc = mean_std([x["final_char"] for x in r.values()])
        fca = mean_std([x["final_captcha"] for x in r.values()])
        vs = f"{(bca[0] - base_best) * 100:+.1f} pts" if base_best is not None and s["name"] != BASELINE else "—"
        seed2 = f"{r[2]['best_captcha']:.3f}" if 2 in r else "—"
        name = describe(s["batch"], s["schedule"], s["lr"])
        md.append(f"| {name} | {fc[0]:.3f} ± {fc[1]:.3f} | {fca[0]:.3f} ± {fca[1]:.3f} | **{bca[0]:.3f} ± {bca[1]:.3f}** | {vs} | "
                  f"{np.mean([x['best_epoch'] for x in r.values()]):.0f} | {np.mean([x['gap'] for x in r.values()]):.3f} | "
                  f"{seed2} | {len(r)}/{len(SEEDS)} |")
    md += ["", "Full per-seed numbers: `summary.txt`. Per-epoch history of every run: `runs.json`.",
           "Plots: `heatmap.png` (mean best captcha accuracy per setup), `curves.png` (validation curves)."]
    (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    write_plots(runs, done, out_dir, epochs)
    print(f"\nSaved summary.txt, summary.md, heatmap.png and curves.png in {out_dir}")


def write_plots(runs, done, out_dir, epochs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Heatmap: batch size (rows) x schedule (columns), mean best captcha accuracy.
    col_labels = [("flat " if s == "flat" else "cosine ") + lr_text(lr) for s, lr in SCHEDULES]
    grid = np.full((len(BATCH_SIZES), len(SCHEDULES)), np.nan)
    finished = {s["name"]: r for s, r in done}
    for i, b in enumerate(BATCH_SIZES):
        for j, (s, lr) in enumerate(SCHEDULES):
            r = finished.get(setup_name(b, s, lr))
            if r:
                grid[i, j] = np.mean([x["best_captcha"] for x in r.values()])
    fig, ax = plt.subplots(figsize=(1.8 * len(SCHEDULES) + 1.5, 3.6))
    im = ax.imshow(grid, cmap="viridis", vmin=0, vmax=max(0.01, np.nanmax(grid)))
    ax.set_xticks(range(len(SCHEDULES)), col_labels)
    ax.set_yticks(range(len(BATCH_SIZES)), [f"batch {b}" for b in BATCH_SIZES])
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if not np.isnan(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:.3f}", ha="center", va="center",
                        color="white" if grid[i, j] < 0.6 * np.nanmax(grid) else "black")
    ax.set_title(f"Mean best validation whole-CAPTCHA accuracy ({epochs} epochs)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_dir / "heatmap.png", dpi=150)
    plt.close(fig)

    # Curves: one panel per setup, train and validation captcha accuracy (mean, shaded min to max).
    fig, axes = plt.subplots(len(BATCH_SIZES), len(SCHEDULES), figsize=(4 * len(SCHEDULES), 10), sharex=True, sharey=True)
    for i, b in enumerate(BATCH_SIZES):
        for j, (s, lr) in enumerate(SCHEDULES):
            ax = axes[i, j]
            name = setup_name(b, s, lr)
            ax.set_title(describe(b, s, lr), fontsize=9)
            hists = [runs[f"{name}/seed{seed}"]["history"] for seed in SEEDS if f"{name}/seed{seed}" in runs]
            for key, color, label in [("train_captcha_acc", "tab:blue", "train"),
                                      ("val_captcha_acc", "tab:orange", "validation")]:
                if not hists:
                    continue
                values = np.array([h[key] for h in hists])
                x = np.arange(1, values.shape[1] + 1)
                ax.plot(x, values.mean(axis=0), color=color, label=label)
                ax.fill_between(x, values.min(axis=0), values.max(axis=0), color=color, alpha=0.2)
            ax.set_ylim(0, 1)
            if i == len(BATCH_SIZES) - 1:
                ax.set_xlabel("epoch")
            if j == 0:
                ax.set_ylabel("whole-CAPTCHA accuracy")
    axes[0, 0].legend(loc="upper left")
    fig.suptitle(f"Whole-CAPTCHA accuracy per setup ({epochs} epochs, mean over seeds, shaded = min to max)")
    fig.tight_layout()
    fig.savefig(out_dir / "curves.png", dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Batch size x learning-rate schedule experiment.")
    parser.add_argument("--epochs", type=int, default=100, help="epochs per run (default 100)")
    parser.add_argument("--batch", type=int, nargs="+", choices=BATCH_SIZES, help="only these batch sizes")
    parser.add_argument("--setup", nargs="+", help="only these setups, e.g. bs64_flat_1e-3 bs16_cosine_3e-3")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help="only these seeds")
    parser.add_argument("--summary", action="store_true", help="print and save the summary from saved runs, no training")
    parser.add_argument("--verbose", action="store_true", help="also print every 10th epoch")
    parser.add_argument("--out", type=Path, help="results folder (default results/scabi_lr_batch/epochs<N>)")
    args = parser.parse_args()

    out_dir = args.out or RESULTS_ROOT / f"epochs{args.epochs}"
    runs_path = out_dir / "runs.json"
    runs = load_runs(runs_path)

    if not args.summary:
        setups = all_setups()
        if args.batch:
            setups = [s for s in setups if s["batch"] in args.batch]
        if args.setup:
            unknown = set(args.setup) - {s["name"] for s in setups}
            if unknown:
                parser.error(f"unknown setup(s) {sorted(unknown)}; choose from {[s['name'] for s in all_setups()]}")
            setups = [s for s in setups if s["name"] in args.setup]

        todo = [(s, seed) for s in setups for seed in args.seeds if f"{s['name']}/seed{seed}" not in runs]
        device = get_device()
        make_deterministic()
        if todo:
            use_local_dataset()
        print(f"Device: {device} | {args.epochs} epochs | {len(todo)} runs to do "
              f"({len(setups) * len(args.seeds) - len(todo)} already saved) | results in {out_dir}")

        for k, (setup, seed) in enumerate(todo, 1):
            start = time.time()
            history = train_one(setup, seed, args.epochs, device, args.verbose)
            seconds = time.time() - start
            runs[f"{setup['name']}/seed{seed}"] = {**setup, "seed": seed, "epochs": args.epochs,
                                                   "seconds": round(seconds, 1), "history": history}
            save_runs(runs, runs_path)
            r = seed_results(history)
            print(f"[{k}/{len(todo)}] {setup['name']:<18} seed {seed} | final char acc {r['final_char']:.3f} | "
                  f"final captcha acc {r['final_captcha']:.3f} | best captcha acc {r['best_captcha']:.3f} "
                  f"(epoch {r['best_epoch']}) | {seconds:.0f}s", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_summary(runs, out_dir, args.epochs)


if __name__ == "__main__":
    main()
