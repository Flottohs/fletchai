"""
Central configuration for Fletchai: hyperparameters, paths, and personal
settings. Edit the values in the "Personal settings" section for your own
data before running data_prep.py.
"""
import os

import torch

# --- Personal settings (edit for your own data) ---
# The exact display name you use in your exported chat logs. Messages sent
# by this name become the model's training targets ("assistant" turns).
YOUR_NAME = os.environ.get("CHATBOT_YOUR_NAME", "Your Name")

# How many prior messages of context to look at before a reply.
CONTEXT_SIZE = 3
# Minimum character length for a reply to be considered "good" training data.
MIN_REPLY_LEN = 6

# --- Paths ---
DATA_DIR = "data"
RAW_CHAT_DIR = os.path.join(DATA_DIR, "raw_chats")
VOCAB_PATH = os.path.join(DATA_DIR, "vocab.json")
TRAIN_DATA_PATH = os.path.join(DATA_DIR, "train_data.pt")
VAL_DATA_PATH = os.path.join(DATA_DIR, "val_data.pt")
MODEL_WEIGHTS_PATH = "fl_model_weights.pth"

# --- Model / training hyperparameters ---
batch_size = 64
block_size = 256
epochs = 10000
eval_interval = 500
learning_rate = 3e-4
eval_iters = 200
n_emb = 384
n_heads = 6
n_layer = 6
dropout = 0.3

device = "cuda" if torch.cuda.is_available() else "cpu"
