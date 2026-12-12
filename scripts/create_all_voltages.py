"""
To voltages:
Same as create_all_spikes.py, but without the delta modulation.
Each EEG channel keeps its voltage value at every sample (128 input channels).
Values are in volts (MNE's SI unit), roughly 1e-5 V.

Creates:
All_voltages.pt:
[voltages([N_trials(0-5639)*N_samples(4.5*256Hz=0-1153)*num_channels(0-127)]) float32,
session(0-2),
subject(0-9),
condition(0-2),
class(0-3)]
"""

import glob
import re
import sys
from pathlib import Path

import mne
import numpy as np
import torch



# Paths are relative to this script's folder (scripts/), so it works from any working directory.
SCRIPT_DIR = Path(__file__).resolve().parent

# The "derivatives" folder. I keep it .gitignored. Ask Ludvig if you want the raw files.
DATASET_FOLDER = str(SCRIPT_DIR / "../data/derivatives")

OUTPUT_FILE = str(SCRIPT_DIR / "../data/All_voltages.pt")



def load_session(fif_file):
    #The EEG signal. We keep only the 128 EEG channels.
    epochs = mne.read_epochs(fif_file, verbose="error")
    epochs.pick("eeg")
    eeg = epochs.get_data()               # shape: [trials, 128 channels, 1153 samples], in volts

    #The labels. One row per trial.
    events_file = fif_file.replace("_eeg-epo.fif", "_events.dat")
    events = np.load(events_file, allow_pickle=True)
    labels = events[:, 1].astype(int)       # which word (0-3)
    conditions = events[:, 2].astype(int)   # which task (0-2)

    return eeg, labels, conditions



all_voltages, all_subjects, all_sessions, all_conditions, all_labels = [], [], [], [], []

fif_files = sorted(glob.glob(f"{DATASET_FOLDER}/**/*_eeg-epo.fif", recursive=True))
if not fif_files:
    sys.exit(f"No *_eeg-epo.fif files found in {DATASET_FOLDER}")

for fif_file in fif_files:
    # Read subject and session number from the file name, e.g. "sub-01_ses-02"
    subject_nr = int(re.search(r"sub-(\d+)", fif_file).group(1)) - 1   # make it 0-9
    session_nr = int(re.search(r"ses-(\d+)", fif_file).group(1)) - 1   # make it 0-2

    eeg, labels, conditions = load_session(fif_file)
    print(f"Subject {subject_nr}, session {session_nr}: {len(eeg)} trials")

    # [trials, channels, samples] -> [trials, samples, channels], same layout as All_spikes.pt.
    # float32, not float16: volts (~1e-5) are below float16's precision range.
    all_voltages.append(eeg.transpose(0, 2, 1).astype(np.float32))
    all_subjects += [subject_nr] * len(eeg)
    all_sessions += [session_nr] * len(eeg)
    all_conditions += conditions.tolist()
    all_labels += labels.tolist()



data = {
    "voltages": torch.from_numpy(np.concatenate(all_voltages, axis=0)),   # [N, 1153, 128]
    "subject": torch.tensor(all_subjects),
    "session": torch.tensor(all_sessions),
    "condition": torch.tensor(all_conditions),
    "label": torch.tensor(all_labels),
}
torch.save(data, OUTPUT_FILE)

print(f"\nSaved {OUTPUT_FILE}")
print("voltages shape:", tuple(data["voltages"].shape))
print("voltage range (V):", data["voltages"].min().item(), "to", data["voltages"].max().item())
print("label values:", data["label"].unique().tolist(), "(should be 0-3)")
print("condition values:", data["condition"].unique().tolist(), "(should be 0-2)")