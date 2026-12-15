# RSynaptic for EEG

EEG signals are continuous time series. They can be encoded into spike trains and processed by an RSynaptic spiking neural network to learn temporal patterns.

![LIF, Synaptic, and RSynaptic neuron models](../img/LIF-Synaptic-RSynaptic.png)

## Internal states

An RSynaptic neuron maintains:

1. **Synaptic current** $I_{\mathrm{syn}}$: Accumulates incoming signals and decays over time.
2. **Membrane potential** $U$: Integrates synaptic current and decays over time.

Its dynamics are approximately:

$$
I_{\mathrm{syn}}[t+1]
=
\alpha I_{\mathrm{syn}}[t]
+ V S[t]
+ I_{\mathrm{in}}[t+1]
$$

$$
U[t+1]
=
\beta U[t]
+ I_{\mathrm{syn}}[t+1]
- R U_{\mathrm{thr}}
$$

- $I_{\mathrm{in}}[t+1]$ is the external input at the next time step.
- $S[t]$ is the neuron's previous output spike.
- $V$ represents the recurrent weight.
- $R$ controls reset behavior.

The recurrent component feeds the neuron's previous output spikes back into its synaptic current.

## EEG processing pipeline

1. **Raw EEG**

   - Electrode recordings with shape `[trials, channels, samples]`.
   - This project uses 128 EEG channels.
2. **Preprocessing**

   - Filtering
   - Normalization
   - Optional frequency-band extraction
3. **Spike encoding**

   - Encode the 128 channels as 256 input neurons:
     - 128 up-neurons
     - 128 down-neurons
   - Record an up or down spike when the channel signal changes beyond a threshold.
4. **RSynaptic SNN**

   - Process spike trains over time.
   - Learn temporal patterns with recurrent synaptic activity.
5. **Classification**

   - Examples include seizure detection and sleep-stage classification.
   - This project performs four-class word classification.

The generated spike tensors have shape `[trials, 1153, 256]`, followed by subject, session, condition, and label metadata.

> The model in [example_usage.py](/home/kaffe/Universitet/ltu/eeg-decoding/scripts/example_usage.py) currently uses `snntorch.Leaky` neurons and has no recurrent connections. Replacing `Leaky` with `RSynaptic` requires adding recurrent weights or using an RSynaptic-compatible recurrent layer.



| Parameter / argument | Purpose |
|---|---|
| `in_features` | Number of neurons represented by the RSynaptic layer. It defines the input and recurrent weight dimensions. |
| `alpha` | Initial synaptic-current decay factor (`0.9` by default). Stored as learnable per-neuron `raw_alpha` (`torch.logit`) and mapped via `torch.sigmoid` so neurons can specialize in short vs. long timescales. |
| `beta` | Initial membrane-potential decay factor (`0.85` by default). Stored as learnable per-neuron `raw_beta` (`torch.logit`) and mapped via `torch.sigmoid`. |
| `threshold` | Membrane potential required for the neuron to emit a spike (`0.2` by default). |
| `recurrent_strength` | Scales the contribution of the recurrent weight matrix to synaptic current (`0.05` by default in `Net`). |
| `reset_strength` | Scales the membrane reset after a spike. |
| `surrogate_slope` | Controls the steepness $k$ of the fast-sigmoid surrogate gradient used during backpropagation (`5.0` by default). |
| `input_current` | External input to a neuron timestep, usually the output of `fc1` or another dense layer. |
| `prev_spike` | Previous spike output, fed back through the recurrent weight matrix. |
| `synaptic_current` | Internal accumulated synaptic current retained between timesteps. |
| `membrane` | Internal membrane potential retained between timesteps. |
| `n_in` | Number of input features in `Net`; defaults to 256 for the 128-channel up/down EEG spike encoding. |
| `n_hidden` | Number of hidden RSynaptic neurons; defaults to 128. |
| `n_out` | Number of output classes; defaults to 4. |
| `x` | EEG spike tensor shaped `[batch, time, 256]`. |
| `batch_size` | Number of EEG trials processed in parallel. |
| `num_steps` | Number of timesteps in `x`; all available timesteps are processed automatically. |
| `n_in` inside `forward` | Checks that the final dimension of `x` matches the `fc1` input size. |
| `device` | Device on which `x` and the model tensors are stored, such as CPU or CUDA. |
| `dtype` | Tensor precision, used when initializing hidden and membrane states. |
| `synaptic` | Batched synaptic-current state for the hidden layer. |
| `spike` | Batched hidden-layer spike state from the previous timestep. |
| `membrane` | Batched membrane-potential state for the hidden layer. |
| `output_membrane` | Accumulated membrane state at the output layer. |
| `output_membranes` | Output membrane trace collected across every timestep. |
| `output_decay` | Learnable per-class decay (`raw_output_decay`, shape `(n_out,)`) initialized from `beta` via `torch.logit` and mapped through `torch.sigmoid`. |

## Implementation & training details

In [rSynaptic.py](../models/rSynaptic.py), the model and training loop include several adaptations for long EEG spike sequences:

- **Learnable time constants**: Synaptic decay (alpha), membrane decay (beta), and output decay are learnable per-neuron or per-class parameters stored in logit space and mapped through a sigmoid once per sequence before the timestep loop.
- **Normalized leaky integration**: Incoming synaptic and recurrent drive is scaled by (1 − alpha) and (1 − beta) (and the output layer by 1 − output_decay), keeping DC gain at 1.0× instead of 66.7×. The input layer bias (`fc1.bias`) is zero-initialized so neurons do not get pinned ON or OFF.
- **Recurrent initialization & strength**: The recurrent weight matrix uses orthogonal initialization for better gradient flow over long sequences, with a default recurrent strength of 0.05 and a firing threshold of 0.2.
- **Fast-sigmoid surrogate, detached reset & TBPTT**: Spiking uses a fast-sigmoid surrogate with slope k = 5.0:

  $$
  \tilde{S}(x) = \frac{1}{2}\left(\frac{k x}{1 + k|x|} + 1\right), \quad x = U - U_{\mathrm{thr}}
  $$

  The forward pass emits exact binary spikes while backpropagation uses the smooth surrogate. Membrane reset is detached from the gradient graph, and Truncated BPTT detaches the hidden state every 64 timesteps (~0.25 s at 256 Hz) while keeping full-sequence state continuity in the forward pass.
- **Optimization & scheduling**: Trains for up to 100 epochs with cross-entropy loss on the time-averaged output membrane potential, Adam (lr = 1e-3), cosine annealing (down to 1e-5), and gradient norm clipping at 1.0 (failing fast on non-finite gradients).
- **Checkpointing, early stopping & diagnostics**: Saves the weights with the highest validation macro-F1, stops early after 15 epochs without improvement, restores the best checkpoint before test evaluation, and prints the mean hidden spike rate each epoch.

### Vanishing gradients: previous attempt vs. current fix

An earlier configuration stalled completely during training:

- **Observed symptoms**: Loss stayed flat around 1.39 (ln 4 ≈ 1.386, random guessing for 4 classes), training accuracy stayed at 25%, macro-F1 hovered around 0.10–0.11 (collapsing to nearly a single predicted class), and early stopping triggered around epoch 34.
- **What caused it**:
  1. **Unscaled fast-sigmoid numerator**: Using $\frac{x}{1 + k|x|}$ without k in the numerator gave a peak derivative of only 1.0 at x = 0 and 0.028 at |x| = 0.2 (for k = 25), roughly 6–12× weaker than standard surrogates, causing gradients to vanish across long EEG sequences.
  2. **Attached reset over long sequences**: Routing gradients through the membrane reset at every timestep (256 Hz) further starved backpropagation through time.
- **Current solution**:
  1. **Scaled fast-sigmoid surrogate**: Multiplies the numerator by k, restoring a healthy surrogate gradient while keeping heavy tails.
  2. **Detached reset**: Prevents noisy or vanishing gradient flow through the membrane reset across hundreds of timesteps.
  3. **Spike-rate monitoring**: Logs the mean hidden spike rate every epoch so dead (~0.000) or saturated (~1.000) hidden layers are caught immediately.

### Exploding gradients & neuron saturation (1,153-step sequences)

After fixing the surrogate numerator, two more failure modes appeared on full 1,153-timestep EEG trials:

1. **Non-finite gradients and NaN loss on batch 1**:
   - **Cause**: With surrogate slope 25.0 (peak derivative 12.5), recurrent strength 0.1, alpha 0.9, and beta 0.85, the coupled recurrent Jacobian had a spectral radius above 1.0, causing gradients to overflow float32 over 1,153 steps.
   - **Fix**: Lowered the surrogate slope to 5.0 and recurrent strength to 0.05, and added Truncated BPTT (detaching hidden state every 64 timesteps) to bound backpropagation depth without interrupting the forward state.
2. **Pinned ON/OFF hidden neurons (spike rate quantized in steps of 1/128)**:
   - **Cause**: Unnormalized alpha = 0.9 and beta = 0.85 integration amplified `fc1.bias` by 66.7×, permanently locking ~44 neurons at 100% firing and ~84 neurons at 0% firing (both far from threshold, giving zero surrogate gradient).
   - **Fix**: Normalized the leaky updates with (1 − alpha), (1 − beta), and (1 − output_decay), zero-initialized `fc1.bias`, and set threshold to 0.2.

## Experiment log & discussion

Dataset: `data/All_spikes.pt` (Solution 1, condition 1 — inner speech), 1,560 train / 338 validation / 338 test trials, shaped (trials, 1153, 256).

| Run | Key settings | Spike rate | Peak train acc / F1 | Best val F1 | Test acc / F1 | Notes |
|---|---|---|---|---|---|---|
| 1 (pre-normalization) | threshold 1.0, slope 5.0, recurrent 0.05, TBPTT 64, unnormalized updates | 0.289–0.351 (quantized 1/128) | 26.8% / 0.1747 | 0.1654 | 24.3% / 0.1598 | Neurons pinned ON/OFF by 66.7× DC gain and bias; collapsed mostly to 1 class (train F1 ≈ 0.10). Early stopped at epoch 39. |
| 2 (normalized, thr 0.2) | (1 − alpha)/(1 − beta)/(1 − output_decay) normalization, zero `fc1.bias`, threshold 0.2, slope 5.0 | 0.002–0.012 | 27.9% / 0.2456 | 0.2331 | 24.3% / 0.2044 | Numerically stable with no single-class collapse (macro-F1 doubled from 0.10 to 0.20–0.24), but hidden layer is too quiet. Early stopped at epoch 55 (test loss 1.3862). |

### Discussion & next steps

- **What improved in Run 2**: Normalizing the leaky updates eliminated the 1/128 neuron-pinning behavior and allowed all 4 classes to be predicted (train macro-F1 rose to 0.2456, val macro-F1 to 0.2331, test macro-F1 to 0.2044).
- **Remaining bottleneck**: With (1 − alpha)(1 − beta) normalization, membrane potential stays small on sparse EEG spikes, so threshold 0.2 leaves the hidden layer nearly silent (spike rate 0.002–0.006). Because the readout layer receives mostly zeros, logits stay near zero and loss stays close to ln 4 ≈ 1.386.
- **Planned next tweak**: Lower threshold from 0.2 to 0.05 (targeting a spike rate of 0.05–0.20) and increase surrogate slope from 5.0 to 10.0 (still stable under 64-step TBPTT and recurrent strength 0.05).
