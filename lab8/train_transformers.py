"""Train tiny BERT and GPT models on the bundled offline corpus.

Examples:
    uv run python train_transformers.py --epochs 20
    uv run python train_transformers.py --smoke --epochs 1 --max-batches 2
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.data import mask_tokens
from src.models import TinyBERT, TinyGPT
from src.tokenizer import Vocabulary, pad_sequences
from src.training import bert_train_step, gpt_train_step


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train tiny BERT and GPT models")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--d-ff", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=24)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--mlm-probability", type=float, default=0.20)
    parser.add_argument("--corpus-repeat", type=int, default=20)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--corpus", type=str, default="data/tiny_corpus.txt")
    parser.add_argument("--out-dir", type=str, default="outputs")
    parser.add_argument("--smoke", action="store_true", help="Use a short corpus slice for a quick pipeline check")
    return parser.parse_args()


def choose_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_lines(path: str, smoke: bool) -> list[str]:
    lines = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise ValueError("corpus is empty")
    return lines[:8] if smoke else lines


def make_loader(
    sequences: list[list[int]],
    pad_id: int,
    max_length: int,
    batch_size: int,
    repeats: int,
) -> DataLoader:
    input_ids, attention_mask = pad_sequences(sequences, pad_id, max_length)
    input_ids = input_ids.repeat((repeats, 1))
    attention_mask = attention_mask.repeat((repeats, 1))
    return DataLoader(TensorDataset(input_ids, attention_mask), batch_size=batch_size, shuffle=True)


def model_kwargs(args: argparse.Namespace, vocab: Vocabulary) -> dict:
    return {
        "vocab_size": len(vocab),
        "pad_id": vocab.pad_id,
        "d_model": args.d_model,
        "num_heads": args.num_heads,
        "num_layers": args.num_layers,
        "d_ff": args.d_ff,
        "max_length": args.max_length,
        "dropout": args.dropout,
    }


def train_bert_epoch(model, loader, optimizer, vocab, args, device, rng):
    totals = {"loss": 0.0, "accuracy": 0.0, "grad_norm": 0.0}
    count = 0
    for batch_index, (input_ids, attention_mask) in enumerate(loader):
        if args.max_batches is not None and batch_index >= args.max_batches:
            break
        input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
        corrupted, labels, selected = mask_tokens(
            input_ids,
            vocab.mask_id,
            len(vocab),
            vocab.special_ids,
            args.mlm_probability,
            rng,
        )
        if not selected.any():
            continue
        stats = bert_train_step(model, corrupted, labels, attention_mask, optimizer)
        for key, value in stats.items():
            totals[key] += value
        count += 1
    if count == 0:
        raise RuntimeError("no MLM targets were sampled; increase mlm-probability")
    return {key: value / count for key, value in totals.items()}


def train_gpt_epoch(model, loader, optimizer, args, device):
    totals = {"loss": 0.0, "accuracy": 0.0, "grad_norm": 0.0}
    count = 0
    for batch_index, (input_ids, _) in enumerate(loader):
        if args.max_batches is not None and batch_index >= args.max_batches:
            break
        stats = gpt_train_step(model, input_ids.to(device), optimizer)
        for key, value in stats.items():
            totals[key] += value
        count += 1
    if count == 0:
        raise RuntimeError("loader produced no GPT batches")
    return {key: value / count for key, value in totals.items()}


def save_curves(history: list[dict], out_dir: Path) -> None:
    matplotlib.use("Agg")
    epochs = range(1, len(history) + 1)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [row["bert_loss"] for row in history], marker="o", label="BERT MLM")
    axes[0].plot(epochs, [row["gpt_loss"] for row in history], marker="s", label="GPT CLM")
    axes[0].set(xlabel="epoch", ylabel="cross entropy", title="Training loss")
    axes[0].legend()
    axes[1].plot(epochs, [row["bert_accuracy"] for row in history], marker="o", label="BERT masked tokens")
    axes[1].plot(epochs, [row["gpt_accuracy"] for row in history], marker="s", label="GPT next token")
    axes[1].set(xlabel="epoch", ylabel="token accuracy", title="Objective accuracy")
    axes[1].legend()
    for axis in axes:
        axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(out_dir / "training_curves.png", dpi=160)
    plt.close(figure)


@torch.no_grad()
def save_bert_demo(model: TinyBERT, vocab: Vocabulary, sentence: str, device, path: Path) -> None:
    ids = vocab.encode(sentence, add_bert_special_tokens=True)
    candidates = [index for index, token_id in enumerate(ids) if token_id not in vocab.special_ids]
    mask_position = candidates[len(candidates) // 2]
    original = vocab.token(ids[mask_position])
    ids[mask_position] = vocab.mask_id
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    logits = model(input_ids)[0, mask_position]
    top_ids = torch.topk(logits, min(5, len(vocab))).indices.tolist()
    masked_tokens = [vocab.token(i) for i in ids]
    lines = [
        "input: " + " ".join(masked_tokens),
        f"original token: {original}",
        "top-5 predictions: " + ", ".join(vocab.token(i) for i in top_ids),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@torch.no_grad()
def save_gpt_demo(model: TinyGPT, vocab: Vocabulary, prompts: list[str], device, path: Path) -> None:
    outputs = []
    for prompt in prompts:
        ids = [vocab.bos_id, *vocab.encode(prompt)]
        prompt_ids = torch.tensor([ids], dtype=torch.long, device=device)
        generated = model.generate(
            prompt_ids,
            max_new_tokens=12,
            top_k=8,
            eos_id=vocab.eos_id,
            do_sample=False,
        )
        outputs.append(f"prompt: {prompt}\noutput: {vocab.decode(generated[0].tolist())}")
    path.write_text("\n\n".join(outputs) + "\n", encoding="utf-8")


def main() -> tuple[TinyBERT, TinyGPT, list[dict]]:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.corpus_repeat <= 0:
        raise ValueError("epochs, batch-size, and corpus-repeat must be positive")
    seed_everything(args.seed)
    device = choose_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lines = load_lines(args.corpus, args.smoke)
    vocab = Vocabulary(lines)
    repeats = 1 if args.smoke else args.corpus_repeat
    bert_sequences = [vocab.encode(line, add_bert_special_tokens=True) for line in lines]
    gpt_sequences = [vocab.encode(line, add_gpt_special_tokens=True) for line in lines]
    bert_loader = make_loader(bert_sequences, vocab.pad_id, args.max_length, args.batch_size, repeats)
    gpt_loader = make_loader(gpt_sequences, vocab.pad_id, args.max_length, args.batch_size, repeats)

    bert = TinyBERT(**model_kwargs(args, vocab)).to(device)
    gpt = TinyGPT(**model_kwargs(args, vocab)).to(device)
    optimizer_bert = torch.optim.AdamW(bert.parameters(), lr=args.lr)
    optimizer_gpt = torch.optim.AdamW(gpt.parameters(), lr=args.lr)
    rng = torch.Generator(device=device).manual_seed(args.seed + 1)

    history = []
    print(f"device={device}; vocabulary={len(vocab)}; sentences={len(lines)}")
    for epoch in range(1, args.epochs + 1):
        bert_stats = train_bert_epoch(bert, bert_loader, optimizer_bert, vocab, args, device, rng)
        gpt_stats = train_gpt_epoch(gpt, gpt_loader, optimizer_gpt, args, device)
        row = {
            "bert_loss": bert_stats["loss"],
            "bert_accuracy": bert_stats["accuracy"],
            "gpt_loss": gpt_stats["loss"],
            "gpt_accuracy": gpt_stats["accuracy"],
        }
        history.append(row)
        print(
            f"epoch {epoch:03d}/{args.epochs}: "
            f"BERT loss={row['bert_loss']:.4f}, acc={row['bert_accuracy']:.3f}; "
            f"GPT loss={row['gpt_loss']:.4f}, acc={row['gpt_accuracy']:.3f}"
        )

    save_curves(history, out_dir)
    save_bert_demo(bert, vocab, lines[0], device, out_dir / "bert_predictions.txt")
    save_gpt_demo(gpt, vocab, ["deep learning", "the transformer"], device, out_dir / "gpt_samples.txt")
    torch.save(
        {"bert": bert.state_dict(), "gpt": gpt.state_dict(), "vocab": vocab.itos, "args": vars(args)},
        out_dir / "checkpoint.pt",
    )
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print("saved training_curves.png, demos, checkpoint.pt, and history.json")
    return bert, gpt, history


if __name__ == "__main__":
    main()

