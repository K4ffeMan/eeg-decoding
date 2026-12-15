import copy
import torch
import copy
import torch.nn as nn
from functions import load
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt


filepath = "data/All_spikes.pt"

train_data = load.spikes(filepath, "train", 1)
val_data   = load.spikes(filepath, "val",   1)
test_data  = load.spikes(filepath, "test",  1)
 
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_data, batch_size=64)
test_loader  = DataLoader(test_data, batch_size=64)

def test_dataloader():
    print(f"Train data: {len(train_loader.dataset)} samples")
    print(f"Validation data: {len(val_loader.dataset)} samples")
    print(f"Test data: {len(test_loader.dataset)} samples")

    for name, loader in (
        ("train", train_loader),
        ("validation", val_loader),
        ("test", test_loader),
    ):
        x, y = next(iter(loader))
        assert x.ndim == 3 and x.shape[-1] == 256, (
            f"Expected {name} inputs shaped [batch, time, 256], got {tuple(x.shape)}"
        )
        assert y.ndim == 1 and y.shape[0] == x.shape[0], (
            f"Expected {name} labels shaped [batch], got {tuple(y.shape)}"
        )

#test_dataloader()


class RSynaptic(nn.Module):
    """A recurrent spiking neuron with separate synaptic-current and membrane states."""

    def __init__(
        self,
        in_features,
        alpha=0.9,
        beta=0.85,
        threshold=0.2,
        recurrent_strength=1.0,
        reset_strength=1.0,
        surrogate_slope=5.0,
    ):
        super().__init__()
        # Change alpha/beta to not be fixed scalar but trainable params
        self.raw_alpha = nn.Parameter(torch.logit(torch.full((in_features,), float(alpha))))
        self.raw_beta = nn.Parameter(torch.logit(torch.full((in_features,), float(beta))))
        self.threshold = threshold
        self.recurrent_strength = recurrent_strength
        self.reset_strength = reset_strength
        self.surrogate_slope = surrogate_slope

        self.recurrent = nn.Linear(in_features, in_features, bias=False)
        nn.init.orthogonal_(self.recurrent.weight)

    # Updates the neuron's state for one timestep
    def forward(self, input_current, prev_spike, synaptic_current, membrane, alpha=None, beta=None):
        if alpha is None:
            alpha = torch.sigmoid(self.raw_alpha)
        if beta is None:
            beta = torch.sigmoid(self.raw_beta)

        synaptic_current = alpha * synaptic_current + (1.0 - alpha) * (
            self.recurrent_strength * self.recurrent(prev_spike)
            + input_current
        )

        membrane = beta * membrane + (1.0 - beta) * synaptic_current

        membrane_for_spike = membrane
        hard_spike = (membrane_for_spike >= self.threshold).to(membrane.dtype)

        # Fast sigmoid surrogate: exact hard spikes in the forward pass, smooth gradient in backprop.
        x_shifted = membrane_for_spike - self.threshold
        fast_sigmoid = 0.5 * (
            self.surrogate_slope * x_shifted
            / (1.0 + self.surrogate_slope * x_shifted.abs())
            + 1.0
        )
        spike = (hard_spike - fast_sigmoid).detach() + fast_sigmoid

        membrane = membrane - self.reset_strength * self.threshold * hard_spike
        return spike, synaptic_current, membrane


class Net(nn.Module):
    def __init__(
        self,
        n_in=256,
        n_hidden=128,
        n_out=4,
        alpha=0.9,
        beta=0.85,
        threshold=0.2,
        recurrent_strength=0.05,
        surrogate_slope=5.0,
    ):
        super().__init__()
        self.n_hidden = n_hidden

        self.fc1 = nn.Linear(n_in, n_hidden)
        nn.init.zeros_(self.fc1.bias)
        self.hidden = RSynaptic(
            n_hidden,
            alpha=alpha,
            beta=beta,
            threshold=threshold,
            recurrent_strength=recurrent_strength,
            surrogate_slope=surrogate_slope,
        )
        self.fc_out = nn.Linear(n_hidden, n_out)

        # Membrane-only output state for stable, continuous 4-class logits.
        self.raw_output_decay = nn.Parameter(torch.logit(torch.full((n_out,), float(beta))))
        self.last_spike_rate = 0.0
    # Handles the entire input sequence 
    def forward(self, x):
        """Classify spike trains shaped [batch, time, 256]."""
        if x.ndim != 3:
            raise ValueError("x must have shape [batch, time, 256]")

        batch_size, num_steps, n_in = x.shape
        if n_in != self.fc1.in_features:
            raise ValueError(f"expected {self.fc1.in_features} input features, got {n_in}")

        device = x.device
        dtype = x.dtype
        synaptic = x.new_zeros(batch_size, self.n_hidden)
        membrane = x.new_zeros(batch_size, self.n_hidden)
        spike = x.new_zeros(batch_size, self.n_hidden)
        output_membrane = x.new_zeros(batch_size, self.fc_out.out_features, device=device, dtype=dtype)
        output_membranes = []
        alpha = torch.sigmoid(self.hidden.raw_alpha)
        beta = torch.sigmoid(self.hidden.raw_beta)
        output_decay = torch.sigmoid(self.raw_output_decay)
        spike_sum = 0.0
        tbptt_steps = 64
        for t in range(num_steps):
            if t > 0 and t % tbptt_steps == 0:
                spike = spike.detach()
                synaptic = synaptic.detach()
                membrane = membrane.detach()

            synaptic_input = self.fc1(x[:, t])
            spike, synaptic, membrane = self.hidden(
                synaptic_input,
                spike,
                synaptic,
                membrane,
                alpha=alpha,
                beta=beta,
            )
            spike_sum += spike.detach().mean().item()

            output_current = self.fc_out(spike)
            output_membrane = (
                output_decay * output_membrane + (1.0 - output_decay) * output_current
            )
            output_membranes.append(output_membrane)

        if not output_membranes:
            raise ValueError("the input time dimension must contain at least one timestep")

        self.last_spike_rate = spike_sum / num_steps
        return torch.stack(output_membranes, dim=0).mean(dim=0)

def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    num_classes = model.fc_out.out_features
    confusion = torch.zeros(
        (num_classes, num_classes), dtype=torch.int64, device=device
    )

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device).long()
            logits = model(x)
            loss = loss_fn(logits, y)

            total_loss += loss.item() * y.numel()
            total_samples += y.numel()
            predictions = logits.argmax(dim=1)
            confusion += torch.bincount(
                y * num_classes + predictions,
                minlength=num_classes**2,
            ).reshape(num_classes, num_classes)

    if total_samples == 0:
        raise ValueError("Cannot evaluate an empty data loader")

    true_positives = confusion.diag().float()
    false_positives = confusion.sum(dim=0).float() - true_positives
    false_negatives = confusion.sum(dim=1).float() - true_positives
    f1_denominator = 2 * true_positives + false_positives + false_negatives
    class_f1 = torch.where(
        f1_denominator > 0,
        2 * true_positives / f1_denominator.clamp_min(1),
        0.0,
    )

    accuracy = true_positives.sum().item() / total_samples
    macro_f1 = class_f1.mean().item()
    return total_loss / total_samples, accuracy, macro_f1


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    epochs = 100
    model = Net().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5
    )
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
        "train_f1": [],
        "val_f1": [],
    }
    best_val_f1 = -1.0
    best_state = None
    patience = 15
    epochs_without_improvement = 0

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_samples = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device).long()

            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0, error_if_nonfinite=True
            )
            optimizer.step()

            total_loss += loss.item() * y.numel()
            total_samples += y.numel()

        if total_samples == 0:
            raise ValueError("Cannot train on an empty data loader")

        scheduler.step()

        train_loss = total_loss / total_samples
        _, train_accuracy, train_f1 = evaluate(
            model, train_loader, loss_fn, device
        )
        val_loss, val_accuracy, val_f1 = evaluate(
            model, val_loader, loss_fn, device
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)
        history["train_f1"].append(train_f1)
        history["val_f1"].append(val_f1)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        print(
            f"Epoch {epoch + 1}: "
            f"loss = {train_loss:.4f}, "
            f"spike rate = {model.last_spike_rate:.3f}, "
            f"train accuracy = {train_accuracy:.1%}, "
            f"train macro-F1 = {train_f1:.4f}, "
            f"val accuracy = {val_accuracy:.1%}, "
            f"val macro-F1 = {val_f1:.4f}"
        )

        if epochs_without_improvement >= patience:
            print(
                f"Early stopping at epoch {epoch + 1} "
                f"(best val macro-F1 = {best_val_f1:.4f})"
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    test_loss, test_accuracy, test_f1 = evaluate(
        model, test_loader, loss_fn, device
    )
    print(
        f"Test: loss = {test_loss:.4f}, "
        f"accuracy = {test_accuracy:.1%}, macro-F1 = {test_f1:.4f}"
    )
    Plot(history)


def Plot(history):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(3, 1, figsize=(8, 12), sharex=True)

    for key, label in (("train_loss", "Train"), ("val_loss", "Validation")):
        axes[0].plot(epochs, history[key], marker="o", label=label)
    axes[0].set_title("Loss")
    axes[0].set_ylabel("Loss")

    for key, label in (
        ("train_accuracy", "Train"),
        ("val_accuracy", "Validation"),
    ):
        axes[1].plot(epochs, history[key], marker="o", label=label)
    axes[1].set_title("Accuracy")
    axes[1].set_ylabel("Accuracy")

    for key, label in (("train_f1", "Train"), ("val_f1", "Validation")):
        axes[2].plot(epochs, history[key], marker="o", label=label)
    axes[2].set_title("Macro-F1")
    axes[2].set_ylabel("F1 score")
    axes[2].set_xlabel("Epoch")

    for axis in axes:
        axis.grid()
        axis.legend()

    fig.tight_layout()
    plt.show()
    



# python -m models.rSynaptic
if __name__ == "__main__":
    train()