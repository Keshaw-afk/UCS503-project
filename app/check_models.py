"""Sanity check: every model in app.py should reproduce its SST-2 test accuracy (872 sentences)."""
import torch
from datasets import load_dataset

import app  # loads the models (app.py sets one thread for latency; undo that here for speed)
torch.set_num_threads(8)

test = load_dataset("nyu-mll/glue", "sst2")["validation"]
sents, labels = list(test["sentence"]), torch.tensor(list(test["label"]))
for name, model in app.loaded.items():
    preds = []
    with torch.no_grad():
        for i in range(0, len(sents), 64):
            enc = app.tok(sents[i:i + 64], return_tensors="pt", truncation=True, max_length=app.MAX_LEN, padding=True)
            preds.append(model(**enc).logits.argmax(-1))
    acc = (torch.cat(preds) == labels).float().mean().item()
    print(f"{name:36s} test acc {acc:.2%}  (report: {app.MODELS[name][2]}%)")
