"""
Training loop for Fletchai.

Run data_prep.py first to generate data/vocab.json, data/train_data.pt,
and data/val_data.pt. Then:

    python train.py

Saves final weights to config.MODEL_WEIGHTS_PATH.
"""
import json
import time

import torch

import config
from model import Fletchai


def load_prepped_data():
    with open(config.VOCAB_PATH, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    vocab_size = vocab["vocab_size"]

    train_data = torch.load(config.TRAIN_DATA_PATH).to(config.device)
    val_data = torch.load(config.VAL_DATA_PATH).to(config.device)
    return vocab_size, train_data, val_data


def get_batch(data_split, batch_size, block_size, device):
    ix = torch.randint(len(data_split) - block_size, (batch_size,))
    x = torch.stack([data_split[i: i + block_size] for i in ix])
    y = torch.stack([data_split[i + 1: i + 1 + block_size] for i in ix])
    return x.to(device), y.to(device)


def main():
    print(f"Using device: {config.device}")
    vocab_size, train_data, val_data = load_prepped_data()

    fl_model = Fletchai(vocab_size=vocab_size).to(config.device)
    optimizer = torch.optim.AdamW(fl_model.parameters(), lr=config.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)

    start_time = time.time()
    print("Starting training")

    for epoch in range(config.epochs):
        xb, yb = get_batch(train_data, config.batch_size, config.block_size, config.device)
        x_valb, y_valb = get_batch(val_data, config.batch_size, config.block_size, config.device)

        logits, loss = fl_model(xb, yb)
        _, val_loss = fl_model(x_valb, y_valb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if epoch % 100 == 0:
            elapsed = (time.time() - start_time) / 60
            print(f"Epoch {epoch}: TrainLoss {loss.item():.4f} | ValLoss {val_loss.item():.4f} | {elapsed:.1f} mins elapsed")

    print("Training complete!")

    torch.save(fl_model.state_dict(), config.MODEL_WEIGHTS_PATH)
    print(f"Model weights saved to {config.MODEL_WEIGHTS_PATH}")


if __name__ == "__main__":
    main()
