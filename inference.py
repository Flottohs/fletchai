"""
Interactive chat loop for a trained Fletchai model.

Run data_prep.py and train.py first. Then:

    python inference.py
"""
import json

import torch

import config
from model import Fletchai


def load_vocab():
    with open(config.VOCAB_PATH, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    # JSON keys are always strings, so itos needs its keys cast back to int.
    stoi = vocab["stoi"]
    itos = {int(k): v for k, v in vocab["itos"].items()}
    return stoi, itos, vocab["vocab_size"]


def main():
    stoi, itos, vocab_size = load_vocab()

    model = Fletchai(vocab_size=vocab_size).to(config.device)
    model.load_state_dict(torch.load(config.MODEL_WEIGHTS_PATH, map_location=config.device))
    model.eval()

    print("-" * 50)
    print("Fletchai is online! Type 'quit' or 'exit' to stop.")

    try:
        temp = float(input("How saucy do you want Fletchai to be? Give a value from 0.5-1.5: "))
    except ValueError:
        print("Invalid number, defaulting to 1.0")
        temp = 1.0

    chat_history = ""

    while True:
        user_input = input("User: ")

        if user_input.lower() in ["quit", "exit"]:
            print("Catch you on the flip side.")
            break

        chat_history += f"User: {user_input}\nYou: "
        context_ints = [stoi[c] for c in chat_history if c in stoi]
        x = torch.tensor(context_ints, dtype=torch.long, device=config.device).unsqueeze(0)

        y = model.generate(x, max_new_tokens=150, temperature=temp)

        out_ints = y[0].tolist()
        full_response = "".join([itos[i] for i in out_ints])
        new_bot_text = full_response[len(chat_history):]

        if "\nUser:" in new_bot_text:
            new_bot_text = new_bot_text.split("\nUser:")[0]

        print(f"Fletchai: {new_bot_text.strip()}")
        chat_history += new_bot_text.strip() + "\n"

        max_history = config.block_size - 150
        if len(chat_history) > max_history:
            chat_history = chat_history[-max_history:]


if __name__ == "__main__":
    main()
