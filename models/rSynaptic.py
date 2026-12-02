import torch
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
        threshold=1.0,
        recurrent_strength=1.0,
        reset_strength=1.0,
        surrogate_slope=25.0,
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.threshold = threshold
        self.recurrent_strength = recurrent_strength
        self.reset_strength = reset_strength
        self.surrogate_slope = surrogate_slope

        self.recurrent = nn.Linear(in_features, in_features, bias=False)
    # Upadtes the neurons state for one timestep
    def forward(self, input_current, prev_spike, synaptic_current, membrane):
        synaptic_current = (
            self.alpha * synaptic_current
            + self.recurrent_strength * self.recurrent(prev_spike)
            + input_current
        )
        membrane = self.beta * membrane + synaptic_current

        membrane_for_spike = membrane
        hard_spike = (membrane_for_spike >= self.threshold).to(membrane.dtype)

        # Fast sigmoid surrogate: exact hard spikes in the forward pass, smooth gradient in backprop.
        sigmoid = torch.sigmoid(
            self.surrogate_slope * (membrane_for_spike - self.threshold)
        )
        spike = (hard_spike - sigmoid).detach() + sigmoid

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
        recurrent_strength=0.01,
    ):
        super().__init__()
        self.n_hidden = n_hidden

        self.fc1 = nn.Linear(n_in, n_hidden)
        self.hidden = RSynaptic(
            n_hidden,
            alpha=alpha,
            beta=beta,
            recurrent_strength=recurrent_strength,
        )
        self.fc_out = nn.Linear(n_hidden, n_out)

        # Membrane-only output state for stable, continuous 4-class logits.
        self.output_decay = beta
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

        for t in range(num_steps):
            synaptic_input = self.fc1(x[:, t])
            spike, synaptic, membrane = self.hidden(
                synaptic_input,
                spike,
                synaptic,
                membrane,
            )

            output_current = self.fc_out(spike)
            output_membrane = self.output_decay * output_membrane + output_current
            output_membranes.append(output_membrane)

        if not output_membranes:
            raise ValueError("the input time dimension must contain at least one timestep")

        return torch.stack(output_membranes, dim=0).mean(dim=0)

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    epochs = 10
    model = Net().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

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

            total_loss += loss.item()

        epoch_loss = total_loss / len(train_loader)
        losses.append(epoch_loss)
        print(f"Epoch {epoch + 1}: loss = {epoch_loss:.4f}")

    Plot(losses)


def Plot(losses):
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(losses) + 1), losses, marker="o")
    plt.title('Training Loss Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid()
    plt.show()




# python -m models.rSynaptic
if __name__ == "__main__":
    train()