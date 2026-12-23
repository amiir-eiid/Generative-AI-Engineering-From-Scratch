"""Generate a small, static PNG training report from the metrics CSV."""
import argparse
import csv
import math
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    output = args.output or args.metrics.with_name("training_curves.png")
    if output.resolve() == args.metrics.resolve() or output.suffix.lower() != ".png":
        parser.error("Output must be a separate PNG file")

    with args.metrics.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("No completed training epochs")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [int(row["epoch"]) for row in rows]
    val_losses = [float(row["val_loss"]) for row in rows]
    best_index = min(range(len(rows)), key=val_losses.__getitem__)
    best_epoch = epochs[best_index]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    ax = axes[0, 0]
    ax.plot(epochs, [float(r["train_loss"]) for r in rows], "o-", label="Train")
    ax.plot(epochs, val_losses, "o-", label="Validation")
    ax.axvline(best_epoch, color="green", linestyle="--", label=f"Best: {best_epoch}")
    ax.set_title("Cross-entropy loss")
    ax.legend()
    ax = axes[0, 1]
    ppl = [float(r["val_perplexity"]) for r in rows]
    ax.plot(epochs, [x if math.isfinite(x) else math.nan for x in ppl], "o-")
    ax.set_title("Validation perplexity")
    if any(not math.isfinite(x) for x in ppl):
        ax.text(0.02, 0.95, "Non-finite values omitted", transform=ax.transAxes, va="top")
    ax = axes[1, 0]
    ax.plot(epochs, [float(r["tokens_per_second"]) for r in rows], "o-")
    ax.set_title("Training throughput")
    ax.set_ylabel("Tokens / second")
    ax = axes[1, 1]
    if all(not r["peak_allocated_mib"] for r in rows):
        ax.text(0.5, 0.5, "CPU run: no CUDA metrics",
                ha="center", va="center", transform=ax.transAxes)
    else:
        for key, label in (("peak_allocated_mib", "Allocated"), ("peak_reserved_mib", "Reserved")):
            ax.plot(epochs, [float(r[key]) if r[key] else math.nan for r in rows],
                    "o-", label=label)
        ax.legend()
    ax.set_title("Peak training VRAM")
    ax.set_ylabel("MiB")
    for ax in axes.flat:
        ax.set_xlabel("Epoch")
        ax.set_xticks(epochs)
        ax.grid(alpha=0.2)
    fig.suptitle(f"Tiny GPT — {rows[0]['precision'].upper()}")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {val_losses[best_index]:.6f}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
