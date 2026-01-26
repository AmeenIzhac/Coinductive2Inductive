#!/usr/bin/env python3
"""Training script for the sequence-to-sequence Transformer model."""
import json
import math
import time
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, random_split

from .model import (
    DEVICE,
    EMB_SIZE,
    NHEAD,
    NUM_ENCODER_LAYERS,
    NUM_DECODER_LAYERS,
    FFN_DIM,
    DROPOUT,
    EncVocab,
    DecVocab,
    Seq2SeqTransformer,
    generate,
    tokenize,
)


# ─────────────────────────────────────────────────────────────────────────────
# Training Hyperparameters
# ─────────────────────────────────────────────────────────────────────────────
# 0.22 on 50000-1
# Get project root directory (parent of src folder)
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"

DATA_PATH = DATA_DIR / "samples100k.json"
BATCH_SIZE = 16
LR = 1.2e-4
# LR = 1.2e-4
# LR = 1.2e-4 w emb_size 512 got 0.82 after 10000 steps then 11000 was 0.6 11250 was 0.75
# LR = 1.2e-4 is about 0.68
# LR = 1e-4 # 0 then 0.05 at 4000 then 0.13 then didnt see 6000 then at 7000 0.25 then 0.34 at 8000 then 0.55 at 9000 then 0.59 at 10000 then 0.42 at 11000 then 0.56 at 11249
# LR = 1e-4 # 0.03 then 0.0
# LR = 1e-4 # 0.03 then 0.02
# LR = 1e-4 # 0.03 then 0.01
# LR = 1e-4 # 0.03 then 0.02
# LR = 9.5e-5 0.01
# LR = 5e-5 0.0
# LR = 5e-5 0.0
# LR = 2e-4 0.02
# LR = 1e-4 0.05
WEIGHT_DECAY = 1e-4
VAL_SPLIT = 0.1
SEED = 42
MIN_FREQ = 1
MAX_SIZE = None
CLIP_NORM = 1.0
TRANSLATE = None


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────
class ParallelTextDataset(Dataset):
    """Dataset for parallel source-target sequence pairs."""
    def __init__(self, pairs):
        self.longest_src = 0
        self.longest_tgt = 0
        self.data = []
        for src_tokens, tgt_tokens in pairs:
            if any(x not in EncVocab.vocab for x in src_tokens) or any(x not in DecVocab.vocab for x in tgt_tokens):
                raise Exception("tokens contains tokens not in vocab")
            src_ids = EncVocab.encode(src_tokens)
            tgt_ids = DecVocab.encode(tgt_tokens)
            self.longest_src = max(self.longest_src, len(src_ids))
            self.longest_tgt = max(self.longest_tgt, len(tgt_ids))
            self.data.append((torch.tensor(src_ids, dtype=torch.long), torch.tensor(tgt_ids, dtype=torch.long)))
        print(f"Longest source seq_len: {self.longest_src}")
        print(f"Longest target seq_len: {self.longest_tgt}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


# ─────────────────────────────────────────────────────────────────────────────
# Utility Functions
# ─────────────────────────────────────────────────────────────────────────────
def format_seconds_to_hms(seconds):
    """Format seconds to HH:MM:SS string."""
    seconds = int(round(seconds))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def set_seed(seed):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collate_fn_builder(src_pad_idx, tgt_pad_idx):
    """Build a collate function for DataLoader."""
    def collate(batch):
        src_batch, tgt_batch = zip(*batch)
        src_batch_padded = pad_sequence(src_batch, padding_value=src_pad_idx)
        tgt_batch_padded = pad_sequence(tgt_batch, padding_value=tgt_pad_idx)
        return src_batch_padded, tgt_batch_padded
    return collate


def read_parallel_corpus(path):
    """Read parallel corpus from JSON file."""
    with path.open("r", encoding="utf-8") as handle:
        raw_data = json.load(handle)
    return [(tokenize(src), tokenize(tgt)) for src, tgt in raw_data]


def generate_square_subsequent_mask(size):
    """Generate a causal mask for the decoder."""
    mask = torch.triu(torch.ones(size, size, device=DEVICE) == 1, diagonal=1)
    mask = mask.float().masked_fill(mask, float("-inf"))
    return mask


def create_mask(src, tgt, src_pad_idx, tgt_pad_idx):
    """Create source and target masks for the transformer."""
    src_seq_len = src.size(0)
    tgt_seq_len = tgt.size(0)

    src_mask = torch.zeros((src_seq_len, src_seq_len), device=DEVICE).type(torch.float32)
    tgt_mask = generate_square_subsequent_mask(tgt_seq_len)

    src_padding_mask = (src.transpose(0, 1) == src_pad_idx).float()
    tgt_padding_mask = (tgt.transpose(0, 1) == tgt_pad_idx).float()

    return src_mask, tgt_mask, src_padding_mask, tgt_padding_mask


# ─────────────────────────────────────────────────────────────────────────────
# Training and Evaluation
# ─────────────────────────────────────────────────────────────────────────────
def train(model, optimizer, dataloader, criterion, src_pad_idx, tgt_pad_idx, longest_src, longest_tgt, clip_norm=1.0):
    """Train the model for one epoch."""
    global BATCH_SIZE
    save_interval = 5000
    test_interval = 1000
    model.train()
    total_loss = 0.0
    step = 0
    start_time = time.time()
    accuracy_per_step = []
    
    for src, tgt in dataloader:
        t0 = time.time()
        src = src.to(DEVICE)
        tgt = tgt.to(DEVICE)
        tgt_input = tgt[:-1, :]

        src_mask, tgt_mask, src_padding_mask, tgt_padding_mask = create_mask(
            src, tgt_input, src_pad_idx, tgt_pad_idx
        )

        logits = model(
            src,
            tgt_input,
            src_mask,
            tgt_mask,
            src_padding_mask,
            tgt_padding_mask,
            src_padding_mask,
        )

        optimizer.zero_grad(set_to_none=True)
        tgt_out = tgt[1:, :]
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        loss.backward()
        if clip_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        optimizer.step()
        total_loss += loss.item()

        t1 = time.time()
        dt = t1 - t0
        
        tokens_processed = BATCH_SIZE * longest_src + BATCH_SIZE * longest_tgt
        tokens_per_sec = tokens_processed / dt
        secs_per_step = (t1 - start_time) / step if step > 0 else 0
        if step % 20 == 0:
            print(f"step {step:5d} of {len(dataloader)} | sec/step: {secs_per_step:.2f} | total: {step * BATCH_SIZE * (longest_src + longest_tgt)} | tok/sec: {tokens_per_sec:.2f} | loss: {loss.item():.6f}")
        if step % test_interval == 0 and step != 0:
            accuracy = test_100(model)
            accuracy_per_step.append((step, accuracy))
            model.train()
        step += 1
        
    end_time = time.time() 
    total_time = end_time - start_time
    print(f"total time: {total_time:.2f} seconds | total tok/sec: {step * BATCH_SIZE * (longest_src + longest_tgt) / total_time:.2f}")
    for step, acc in accuracy_per_step:
        print(f"accuracy at step {step}: {acc}")
    return total_loss / len(dataloader)


@torch.no_grad()
def evaluate(model, dataloader, criterion, src_pad_idx, tgt_pad_idx):
    """Evaluate the model on a validation set."""
    model.eval()
    total_loss = 0.0
    for src, tgt in dataloader:
        src = src.to(DEVICE)
        tgt = tgt.to(DEVICE)

        tgt_input = tgt[:-1, :]

        src_mask, tgt_mask, src_padding_mask, tgt_padding_mask = create_mask(
            src, tgt_input, src_pad_idx, tgt_pad_idx)

        logits = model(
            src,
            tgt_input,
            src_mask,
            tgt_mask,
            src_padding_mask,
            tgt_padding_mask,
            src_padding_mask)

        tgt_out = tgt[1:, :]
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        total_loss += loss.item()

    return total_loss / len(dataloader)


def test_100(model):
    """Test model accuracy on the test set."""
    with open(DATA_DIR / "test-samples.json", "r") as f:
        data = json.load(f)
    cnt = 0
    for src, tgt in data:
        pred = generate(model, src)
        if pred == tgt:
            cnt += 1
    accuracy = cnt / len(data)
    print(f"accuracy: {accuracy}")
    return accuracy


# ─────────────────────────────────────────────────────────────────────────────
# Main Training Loop
# ─────────────────────────────────────────────────────────────────────────────
def main():
    set_seed(SEED)

    tokenised_pairs = read_parallel_corpus(Path(DATA_PATH))

    dataset = ParallelTextDataset(tokenised_pairs)

    val_size = int(len(dataset) * VAL_SPLIT)
    train_size = len(dataset) - val_size

    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(SEED))

    collate_fn = collate_fn_builder(EncVocab.pad_index(), DecVocab.pad_index())
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    model = Seq2SeqTransformer(
        num_encoder_layers=NUM_ENCODER_LAYERS,
        num_decoder_layers=NUM_DECODER_LAYERS,
        emb_size=EMB_SIZE,
        nhead=NHEAD,
        dim_feedforward=FFN_DIM,
        dropout=DROPOUT,
    ).to(DEVICE)

    model = torch.compile(model)
    
    print("total params: ", sum(p.numel() for p in model.parameters()))

    criterion = nn.CrossEntropyLoss(ignore_index=DecVocab.pad_index())
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY)
    
    train_loss = train(
        model,
        optimizer,
        train_loader,
        criterion,
        EncVocab.pad_index(),
        DecVocab.pad_index(),
        dataset.longest_src,
        dataset.longest_tgt,
        clip_norm=CLIP_NORM)

    test_100(model)

    metrics = [f"train_loss={train_loss:.4f}", f"train_ppl={math.exp(train_loss):.2f}"]
    if val_loader is not None:
        val_loss = evaluate(
            model,
            val_loader,
            criterion,
            EncVocab.pad_index(),
            DecVocab.pad_index())

        metrics.extend([f"val_loss={val_loss:.4f}", f"val_ppl={math.exp(val_loss):.2f}"])
    print(" | ".join(metrics))
    
    model_path = DATA_DIR / "model.pt"
    torch.save({ 'model': model.state_dict() }, model_path)
    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    main()
