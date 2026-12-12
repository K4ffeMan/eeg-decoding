"""

Function for loading data.

Solution 1(inter-subject)(35-50% SOTA)
Session 1 and 2 = train
Session 3 = val and test

Solution 2 (leave-one-subject-out)(25% SOTA)
Subject 1-8 = train
Subject 9 = val
Subject 10 = test

start and end time is to be able to crop to just the signal when the subject is thinking/pronouncing or visualising the direction



Load data:
set = load.spikes(filepath, set_type, solution, condition,start_time, end_time)
set = load.voltages(filepath, set_type, solution, condition,start_time, end_time)
ex.
train = load.spikes(“home/usr/all_spikes.pt”, train, 1,0)
val = load.spikes(“home/usr/all_spikes.pt”,val 1,0)
test = load.spikes(“home/usr/all_spikes.pt”, test, 1,0)

train = load.voltages(“home/usr/all_voltages.pt”, train, 1,0)


Or (I'll fix this later)

filepath = config.All_spikes_filepath
set_type = config.All_spikes_set_type
solution = config.All_spikes_set_type


"""

import torch
from torch.utils.data import TensorDataset

SAMPLE_RATE = 256   # Hz

# Euclidean alignment: shrink each session's mean covariance slightly towards the identity.
# Needed because ICA removed some components, so the covariance is not full rank.
EA_SHRINK = 1e-3

_cache = {}
_align_cache = {}


def spikes(filepath, set_type, solution, condition=1, start_time=None, end_time=None):
    """
    filepath   : path to All_spikes.pt
    set_type   : "train", "val" or "test"
    solution   : 1 (across sessions) or 2 (across subjects)
    condition  : 0 = pronounced, 1 = inner speech (default), 2 = visualized
    start_time,
    end_time   : optional, in seconds from the start of the trial, to keep only
                 part of each trial (e.g. the action interval). None = keep all.

    Returns a TensorDataset where each item is (spikes [time, 256], label).
    """
    return _load(filepath, "spikes", set_type, solution, condition, start_time, end_time)


def voltages(filepath, set_type, solution, condition=1, start_time=None, end_time=None, align=False):
    """
    Same as spikes(), but for All_voltages.pt.

    align      : False = raw voltages in volts (~1e-5), not normalized.
                 True  = Euclidean alignment per session (subject + session): each
                         session is whitened with its own mean channel covariance, so
                         all sessions look statistically alike. Uses no labels, and only
                         the cropped time window. Values are then ~1, not volts.

    Returns a TensorDataset where each item is (voltages [time, 128], label).
    """
    return _load(filepath, "voltages", set_type, solution, condition, start_time, end_time, align)


def _alignment_matrices(filepath, data, key, first, last):
    """
    One whitening matrix R^(-1/2) per session, where R is the mean covariance of all
    trials in that session (every condition) inside the time window [first:last].
    Cached, so it is only computed once per file and time window.
    """
    cache_key = (filepath, key, first, last)
    if cache_key not in _align_cache:
        groups = data["subject"] * 3 + data["session"]
        matrices = {}
        for g in groups.unique().tolist():
            trials = data[key][groups == g, first:last, :].double()   # [trials, time, channels]
            trials = trials - trials.mean(1, keepdim=True)
            cov = torch.einsum("ntc,ntd->cd", trials, trials) / (trials.shape[0] * trials.shape[1])

            n_channels = cov.shape[0]
            identity = torch.eye(n_channels, dtype=cov.dtype)
            cov = (1 - EA_SHRINK) * cov + EA_SHRINK * cov.trace() / n_channels * identity

            eigval, eigvec = torch.linalg.eigh(cov)
            matrices[g] = (eigvec @ torch.diag(eigval.rsqrt()) @ eigvec.T).float()
        _align_cache[cache_key] = matrices
    return _align_cache[cache_key]


def _load(filepath, key, set_type, solution, condition, start_time, end_time, align=False):
    # Shared by spikes() and voltages(), so both get exactly the same split and cropping.

    if filepath not in _cache:
        _cache[filepath] = torch.load(filepath)
    data = _cache[filepath]

    subject = data["subject"]
    session = data["session"]

    if set_type not in ("train", "val", "test"):
        raise ValueError('set_type must be "train", "val" or "test"')


    if solution == 1:
        #session 3 is split in two halves: every other trial goes to val, the rest to test.
        trial_nr = torch.arange(len(session))
        if set_type == "train":
            chosen = (session == 0) | (session == 1)
        elif set_type == "val":
            chosen = (session == 2) & (trial_nr % 2 == 0)
        elif set_type == "test":
            chosen = (session == 2) & (trial_nr % 2 == 1)

    elif solution == 2:
        if set_type == "train":
            chosen = subject <= 7
        elif set_type == "val":
            chosen = subject == 8
        elif set_type == "test":
            chosen = subject == 9

    else:
        raise ValueError("solution must be 1 or 2")

    # Only keep the condition we want (inner speech by default)
    chosen = chosen & (data["condition"] == condition)

    x = data[key][chosen]
    y = data["label"][chosen]


    first = 0 if start_time is None else int(start_time * SAMPLE_RATE)
    last = x.shape[1] if end_time is None else int(end_time * SAMPLE_RATE)
    x = x[:, first:last, :]


    if align:
        if key != "voltages":
            raise ValueError("align=True only works for voltages, not spikes")
        matrices = _alignment_matrices(filepath, data, key, first, last)
        groups = (data["subject"] * 3 + data["session"])[chosen]
        aligned = torch.empty(x.shape, dtype=torch.float32)
        for g in groups.unique().tolist():
            in_group = groups == g
            # x is [trials, time, channels]; the matrix is symmetric, so x @ W == (W x^T)^T
            aligned[in_group] = x[in_group].float() @ matrices[g]
        x = aligned

    print(f"{set_type}: {len(y)} trials, {key} shape {tuple(x.shape)}" + ("  (aligned)" if align else ""))

    return TensorDataset(x.float(), y)