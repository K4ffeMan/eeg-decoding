import random
import sys
from pathlib import Path

import numpy as np
import snntorch as snn
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader

# Paths are relative to this script's folder, so it works from any working directory.
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.append(str(SCRIPT_DIR / ".."))
from functions import load

FILEPATH = str(SCRIPT_DIR / "../data/All_voltages.pt")
MODEL_FILE = str(SCRIPT_DIR / "../models/snn_voltages_example.pt")


# ---------------- Settings ----------------
SOLUTION = 1
TEST_CONDITION = 1              # val/test on: 0 = pronounced, 1 = inner speech, 2 = visualized
TRAIN_CONDITIONS = (0, 1, 2)    # same 4 words in every condition -> ~2.5x more training data.
                                # Set to (TEST_CONDITION,) to train on one condition only.
START_TIME, END_TIME = 1.5, 3.5 # action interval is 1.0-3.5 s; 1.5-3.5 skips the cue response
ALIGN = False                    # Euclidean alignment per session (see load.voltages)
DOWNSAMPLE = 4                  # 256 Hz -> 64 Hz: 512 -> 128 time steps (easier to train)
N_HIDDEN = 64
DROPOUT = 0.3
EPOCHS = 40
LR = 1e-3
WEIGHT_DECAY = 1e-2
SEED = 0
# ------------------------------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

time_kwargs = dict(start_time=START_TIME, end_time=END_TIME, align=ALIGN)
train = ConcatDataset([load.voltages(FILEPATH, "train", SOLUTION, condition=c, **time_kwargs)
                       for c in TRAIN_CONDITIONS])
val = load.voltages(FILEPATH, "val", SOLUTION, condition=TEST_CONDITION, **time_kwargs)
test = load.voltages(FILEPATH, "test", SOLUTION, condition=TEST_CONDITION, **time_kwargs)

train_loader = DataLoader(train, batch_size=32, shuffle=True)
val_loader = DataLoader(val, batch_size=64)
test_loader = DataLoader(test, batch_size=64)


class SNN(nn.Module):
    def __init__(self, n_in=128, n_hidden=N_HIDDEN, n_out=4, dropout=DROPOUT,
                 downsample=DOWNSAMPLE, clip=5.0):
        super().__init__()
        self.downsample_factor = downsample
        self.clip = clip
        self.n_hidden = n_hidden
        self.n_out = n_out

        self.fc1 = nn.Linear(n_in, n_hidden)       # voltages -> input current (learned spatial filter)
        # One learnable time constant per hidden neuron, spread from fast to slow.
        # At 64 Hz: beta 0.5 -> tau ~ 23 ms, beta 0.95 -> tau ~ 300 ms.
        self.lif1 = snn.Leaky(beta=torch.linspace(0.5, 0.95, n_hidden), learn_beta=True)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(n_hidden, n_out)
        self.lif2 = snn.Leaky(beta=0.9, reset_mechanism="none")
        self.rate = 0.0

    def downsample(self, x):
        # Average blocks of samples: [batch, time, ch] -> [batch, time / d, ch]
        d = self.downsample_factor
        if d > 1:
            b, t, c = x.shape
            t = t // d * d
            x = x[:, :t].reshape(b, t // d, d, c).mean(2)
        return x

    def normalize(self, x):
        # x is in volts (~1e-5), far too small to make a LIF fire.
        # z-score each channel within its own trial, then clip artifacts.
        x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-12)
        return x.clamp(-self.clip, self.clip)

    def forward(self, x):
        x = self.normalize(self.downsample(x.float()))
        b = x.shape[0]
        mem1 = torch.zeros(b, self.n_hidden, device=x.device)
        mem2 = torch.zeros(b, self.n_out, device=x.device)
        out_mem, spikes1 = [], []
        for t in range(x.shape[1]):
            spk1, mem1 = self.lif1(self.fc1(x[:, t]), mem1)
            _, mem2 = self.lif2(self.fc2(self.drop(spk1)), mem2)
            out_mem.append(mem2)
            spikes1.append(spk1)
        self.rate = torch.stack(spikes1).mean().item()   # fraction of hidden neurons firing per step
        return torch.stack(out_mem).mean(0)


model = SNN().to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
loss_fn = nn.CrossEntropyLoss()


def run_epoch(loader, training):
    model.train(training)
    total_loss = correct = total = 0
    rates = []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            loss = loss_fn(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            total += len(y)
            rates.append(model.rate)
    return total_loss / total, correct / total, sum(rates) / len(rates)


# Pick the best epoch by val loss: with only a few hundred val trials,
# val accuracy jumps around by several % from noise alone.
best_val_loss, best_state, best_epoch = float("inf"), None, 0
for epoch in range(EPOCHS):
    train_loss, train_acc, rate = run_epoch(train_loader, training=True)
    val_loss, val_acc, _ = run_epoch(val_loader, training=False)
    scheduler.step()
    print(f"epoch {epoch + 1:2d}  train loss {train_loss:.3f} acc {train_acc:.1%}  "
          f"val loss {val_loss:.3f} acc {val_acc:.1%}  lif1 rate {rate:.1%}")
    if val_loss < best_val_loss:
        best_val_loss, best_epoch = val_loss, epoch + 1
        best_state = {k: v.clone() for k, v in model.state_dict().items()}


model.load_state_dict(best_state)
_, best_val_acc, _ = run_epoch(val_loader, training=False)
_, test_acc, _ = run_epoch(test_loader, training=False)

settings = dict(solution=SOLUTION, test_condition=TEST_CONDITION, train_conditions=TRAIN_CONDITIONS,
                start_time=START_TIME, end_time=END_TIME, align=ALIGN, downsample=DOWNSAMPLE,
                n_hidden=N_HIDDEN, dropout=DROPOUT, seed=SEED)
torch.save({"state_dict": best_state, "settings": settings, "val_acc": best_val_acc}, MODEL_FILE)
print(f"\nSaved best model (epoch {best_epoch}, val acc {best_val_acc:.1%}) to {MODEL_FILE}")
print(f"Test accuracy: {test_acc:.1%}  (chance = 25%)")