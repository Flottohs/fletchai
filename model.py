"""
Fletchai model architecture: a small decoder-only Transformer
(GPT-style), built from scratch in PyTorch.

    SelfAttention      - a single attention head
    MultiHeadAttention - several SelfAttention heads run in parallel
    FeedForward        - per-token MLP
    Block               - one Transformer block (attention + feed-forward)
    Fletchai            - embedding table + stack of Blocks + LM head
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import config

block_size = config.block_size
n_emb = config.n_emb
n_heads = config.n_heads
n_layer = config.n_layer
dropout = config.dropout
device = config.device


class SelfAttention(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_emb, head_size, bias=False)
        self.query = nn.Linear(n_emb, head_size, bias=False)
        self.value = nn.Linear(n_emb, head_size, bias=False)

        # Causal mask: tokens can only attend to earlier positions.
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)    # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)
        v = self.value(x)  # (B, T, head_size)

        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)  # (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        out = wei @ v
        return out


class MultiHeadAttention(nn.Module):
    def __init__(self, n_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([SelfAttention(head_size) for _ in range(n_heads)])
        self.proj = nn.Linear(n_emb, n_emb)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.proj(out)
        return out


class FeedForward(nn.Module):
    def __init__(self, n_emb):
        super().__init__()
        self.stack = nn.Sequential(
            nn.Linear(in_features=n_emb, out_features=n_emb * 4),
            nn.ReLU(),
            nn.Linear(in_features=4 * n_emb, out_features=n_emb),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.stack(x)


class Block(nn.Module):
    def __init__(self, n_emb, n_heads):
        super().__init__()
        head_size = n_emb // n_heads
        self.sa = MultiHeadAttention(n_heads, head_size)
        self.ffd = FeedForward(n_emb)
        self.ln1 = nn.RMSNorm(n_emb)
        self.ln2 = nn.RMSNorm(n_emb)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffd(self.ln2(x))
        return x


class Fletchai(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embeddings = nn.Embedding(vocab_size, n_emb)
        self.positional_emb = nn.Embedding(block_size, n_emb)
        self.blocks = nn.Sequential(*[Block(n_emb, n_heads=n_heads) for _ in range(n_layer)])
        self.ln_final = nn.LayerNorm(n_emb)
        self.decoder = nn.Linear(n_emb, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        emb = self.embeddings(idx)
        pos_emb = self.positional_emb(torch.arange(T, device=device))
        x = emb + pos_emb

        x = self.blocks(x)
        x = self.ln_final(x)

        logits = self.decoder(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            flattened_logits = logits.view(B * T, C)
            flattened_targets = targets.view(B * T)
            loss = F.cross_entropy(flattened_logits, flattened_targets)

        return logits, loss

    def generate(self, idx, max_new_tokens, temperature=1.0):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond, targets=None)
            logits = logits[:, -1, :]  # (B, C)
            logits = logits / temperature
            probs = F.softmax(logits, dim=-1)  # (B, C)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)  # (B, T+1)

        return idx
