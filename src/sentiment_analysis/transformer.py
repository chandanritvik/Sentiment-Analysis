"""Optional transformer baseline (DistilBERT) for binary sentiment.

Deliberately implemented as a small manual training loop rather than a Trainer
wrapper: it keeps the dependency surface small, makes the epoch/validation logic
explicit, and works identically on CPU, CUDA and Apple MPS.

The transformer is *optional*.  The classical pipeline is the default because
it is fast, interpretable and competitive; the transformer exists to quantify
what the extra compute buys.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import config


def _device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _batches(encodings, labels, batch_size, shuffle, seed=config.SEED):
    import torch

    n = len(labels)
    idx = np.arange(n)
    if shuffle:
        np.random.default_rng(seed).shuffle(idx)
    for start in range(0, n, batch_size):
        batch = torch.as_tensor(idx[start : start + batch_size], dtype=torch.long)
        yield (
            {k: v[batch] for k, v in encodings.items()},
            torch.tensor(labels[batch.numpy()], dtype=torch.long),
        )


def train(
    train_texts,
    train_labels,
    val_texts,
    val_labels,
    *,
    model_name: str = config.TRANSFORMER_MODEL,
    epochs: int = 2,
    batch_size: int = 32,
    lr: float = 2e-5,
    max_len: int = config.TRANSFORMER_MAX_LEN,
    output_dir: Path | None = None,
    verbose: bool = True,
) -> dict:
    import torch
    from torch.optim import AdamW
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    output_dir = Path(output_dir or config.ARTIFACTS_DIR / "transformer")
    output_dir.mkdir(parents=True, exist_ok=True)
    device = _device()

    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    model.to(device)

    def encode(texts):
        return tokenizer(
            list(texts), truncation=True, padding="max_length", max_length=max_len,
            return_tensors="pt",
        )

    train_enc = encode(train_texts)
    val_enc = encode(val_texts)
    train_labels = np.asarray(train_labels)
    val_labels = np.asarray(val_labels)

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, (len(train_labels) // batch_size) * epochs)
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1.0, end_factor=0.1, total_iters=total_steps
    )

    history = []
    best_f1, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for step, (batch, y) in enumerate(
            _batches(train_enc, train_labels, batch_size, True, seed=config.SEED + epoch), 1
        ):
            batch = {k: v.to(device) for k, v in batch.items()}
            y = y.to(device)
            optimizer.zero_grad()
            out = model(**batch, labels=y)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += out.loss.item()
            if verbose and step % 50 == 0:
                print(f"  epoch {epoch} step {step} loss {running / step:.4f}", flush=True)

        val_prob = predict_proba(model, tokenizer, val_texts, batch_size=batch_size, device=device, max_len=max_len)
        from sklearn.metrics import f1_score

        val_f1 = f1_score(val_labels, (val_prob >= 0.5).astype(int), average="macro")
        history.append({"epoch": epoch, "train_loss": round(running / max(1, step), 4), "val_macro_f1": round(float(val_f1), 4)})
        if verbose:
            print(f"epoch {epoch}: train_loss={running / max(1, step):.4f} val_macro_f1={val_f1:.4f}", flush=True)
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    (output_dir / "training_history.json").write_text(json.dumps(history, indent=2))
    return {"output_dir": str(output_dir), "history": history, "best_val_macro_f1": round(float(best_f1), 4)}


def predict_proba(model, tokenizer, texts, *, batch_size=64, device=None, max_len=config.TRANSFORMER_MAX_LEN):
    import torch

    device = device or _device()
    model.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            chunk = list(texts[start : start + batch_size])
            enc = tokenizer(chunk, truncation=True, padding=True, max_length=max_len, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            probs.append(torch.softmax(logits, dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(probs)


def load(output_dir: Path | None = None):
    """Load a saved transformer for inference. Returns (model, tokenizer, device)."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    output_dir = Path(output_dir or config.ARTIFACTS_DIR / "transformer")
    tokenizer = AutoTokenizer.from_pretrained(output_dir)
    model = AutoModelForSequenceClassification.from_pretrained(output_dir)
    device = _device()
    model.to(device)
    model.eval()
    return model, tokenizer, device


def score_texts(texts, output_dir: Path | None = None) -> np.ndarray:
    model, tokenizer, device = load(output_dir)
    return predict_proba(model, tokenizer, list(texts), device=device)
