# Fletchai

A small decoder-only Transformer (GPT-style), built from scratch in PyTorch,
trained to imitate a specific person's texting style from exported WhatsApp
chat logs.

## How it works

1. **`data_prep.py`** — parses exported WhatsApp `.txt` chats into
   (context, reply) pairs, builds a character-level vocabulary, and saves
   everything to `data/`.
2. **`model.py`** — the architecture: self-attention heads, multi-head
   attention, feed-forward blocks, and the `Fletchai` model that ties them
   together (embedding table + Transformer blocks + LM head).
3. **`train.py`** — trains the model on the prepped data and saves weights.
4. **`inference.py`** — loads the trained weights and starts an interactive
   chat loop.

All shared settings (hyperparameters, file paths, your name as it appears in
chat exports) live in `config.py`.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

1. Export chats from WhatsApp (**Settings > Export Chat > Without Media**)
   and drop the resulting `.txt` files into `data/raw_chats/`.
2. Set your display name so the model knows which messages are yours:
   ```bash
   export CHATBOT_YOUR_NAME="Your Name"
   ```
   (or edit `YOUR_NAME` directly in `config.py`)
3. Prep the data:
   ```bash
   python data_prep.py
   ```
4. Train:
   ```bash
   python train.py
   ```
5. Chat with it:
   ```bash
   python inference.py
   ```

## Notes

- `data/` and `*.pth` model weights are gitignored — this repo ships the
  code, not anyone's private conversations. Do not commit real chat exports
  or trained weights derived from them.
- The model is a character-level Transformer, so it takes a while to train
  and needs a reasonably sized dataset (a few thousand messages minimum) to
  produce coherent output.
- Loss guide: ~0.01–0.20 is confident/good, ~0.5–0.7 is hesitant,
  2.3+ is close to random guessing.
