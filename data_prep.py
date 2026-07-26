"""
Data pipeline: turns exported WhatsApp-style chat logs into a character-level
training set for Fletchai.

Usage:
    1. Export your WhatsApp chats (Settings > Export Chat > Without Media)
       for each conversation you want to train on.
    2. Drop the resulting .txt files into data/raw_chats/
       (this directory is gitignored — never commit real chat logs).
    3. Set CHATBOT_YOUR_NAME (or edit config.YOUR_NAME) to match the exact
       display name you use in those chats.
    4. Run: python data_prep.py

Produces:
    data/vocab.json       - stoi/itos character mappings
    data/train_data.pt    - encoded training tensor
    data/val_data.pt      - encoded validation tensor
"""
import glob
import json
import os
import re

import torch

import config


def load_raw_chats(raw_chat_dir: str) -> str:
    """Concatenate every .txt file found in raw_chat_dir."""
    text = ""
    chat_files = sorted(glob.glob(os.path.join(raw_chat_dir, "*.txt")))
    if not chat_files:
        raise FileNotFoundError(
            f"No .txt chat exports found in '{raw_chat_dir}'. "
            "Export your chats from WhatsApp and place them there first."
        )
    for path in chat_files:
        with open(path, "r", encoding="utf-8") as f:
            text += f.read() + "\n"
        print(f"Loaded {os.path.basename(path)}")
    return text


def clean_message(msg: str) -> str:
    msg = msg.replace("‎", "")
    system_patterns = [
        r"You deleted this message\.",
        r"Voice call.*",
        r"Video call.*",
        r"Missed call.*",
        r"This message was deleted\.",
    ]
    for pattern in system_patterns:
        msg = re.sub(pattern, "", msg, flags=re.IGNORECASE)
    msg = msg.strip()
    if len(msg.split()) == 1 and len(msg) <= 3:
        return ""
    return msg


def parse_chat(raw_text: str, your_name: str):
    pattern = r"\[\d{2}/\d{2}/\d{4}, \d{2}:\d{2}:\d{2}\] (.*?): (.*)"
    messages = []
    for line in raw_text.split("\n"):
        match = re.match(pattern, line)
        if match:
            speaker, msg = match.groups()
            speaker = "You" if speaker == your_name else "User"
            msg = clean_message(msg)
            if msg:
                messages.append((speaker, msg))
    return messages


def merge_messages(messages):
    merged = []
    for speaker, msg in messages:
        if merged and merged[-1][0] == speaker:
            merged[-1] = (speaker, merged[-1][1] + " " + msg)
        else:
            merged.append((speaker, msg))
    return merged


def is_good_reply(msg: str, min_reply_len: int) -> bool:
    weak = ["ok", "k", "kk", "yh", "yeah", "thanks", "ok thanks", "wanna", "no", "yes"]
    return len(msg) >= min_reply_len and msg.lower() not in weak


def build_pairs(messages, context_size: int, min_reply_len: int):
    pairs = []
    for i in range(len(messages)):
        speaker, msg = messages[i]
        if speaker != "You" or not is_good_reply(msg, min_reply_len):
            continue
        start = max(0, i - context_size)
        context = messages[start:i]
        if not context or not any(s == "User" for s, _ in context) or context[-1][0] != "User":
            continue

        same_speaker_streak = 1
        for j in range(len(context) - 1, 0, -1):
            if context[j][0] == context[j - 1][0]:
                same_speaker_streak += 1
            else:
                break
        if same_speaker_streak >= 3:
            continue

        clean_context = []
        for s, m in reversed(context):
            clean_context.insert(0, (s, m))
            if s == "User":
                break

        context_text = "\n".join([f"{s}: {m}" for s, m in clean_context])
        pair = f"{context_text}\nYou: {msg}\n"
        if pairs and pair == pairs[-1]:
            continue
        pairs.append(pair)
    return pairs


def main():
    os.makedirs(config.DATA_DIR, exist_ok=True)

    text = load_raw_chats(config.RAW_CHAT_DIR)
    messages = merge_messages(parse_chat(text, config.YOUR_NAME))
    pairs = build_pairs(messages, config.CONTEXT_SIZE, config.MIN_REPLY_LEN)
    print("Data processed. Total pairs:", len(pairs))

    full_training_text = "".join(pairs)
    chars = sorted(list(set(full_training_text)))
    vocab_size = len(chars)
    print(f"Vocab size: {vocab_size}")

    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}

    with open(config.VOCAB_PATH, "w", encoding="utf-8") as f:
        json.dump({"stoi": stoi, "itos": itos, "vocab_size": vocab_size}, f)
    print(f"Vocab saved to {config.VOCAB_PATH}")

    data = torch.tensor([stoi[c] for c in full_training_text], dtype=torch.long)
    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]

    torch.save(train_data, config.TRAIN_DATA_PATH)
    torch.save(val_data, config.VAL_DATA_PATH)
    print(f"Train/val tensors saved to {config.TRAIN_DATA_PATH}, {config.VAL_DATA_PATH}")


if __name__ == "__main__":
    main()
