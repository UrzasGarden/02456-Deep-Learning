from src import model, train_23, generator
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from time import perf_counter
from tqdm import tqdm

# parameters (same as the balanced run in Task 2.5)
hidUnits = 64
num_epochs = 20000
lmb_phs = 1e-5
lmb_ic = 1
init_scale = 10

gen = generator.generate_dataset()
inputs, targets = gen.return_data()
inputs_val, targets_val = gen.return_data(mn=0.5, mx=1, amount=50)
t_test = np.linspace(0, 1, 1000)
true = gen.closed_form(t_test)
names = ["W1", "b1", "W2", "b2"]


def make_trainer(dtype=torch.float32):
    torch.manual_seed(0)                       # identical initial weights every time
    net = model.simple_feed_forward(hiddenUnits=hidUnits)
    with torch.no_grad():
        net.hidden_layer.weight.uniform_(-init_scale, init_scale)
        net.hidden_layer.bias.uniform_(-init_scale, init_scale)
    net = net.to(dtype)
    tr = train_23.Trainer(net, "cpu", inputs.to(dtype), targets.to(dtype),
                          inputs_val.to(dtype), targets_val.to(dtype),
                          lambda_phys=lmb_phs, lambda_ic=lmb_ic)
    for name in ["x_data", "y_data", "x_phys", "x_ic"]:
        setattr(tr, name, getattr(tr, name).to(dtype))
    return tr


def hand_gradients(tr):
    with torch.no_grad():
        gd, gp, gi = tr.data_gradients(), tr.phys_gradients(), tr.IC_gradients()
        return [d + tr.lambda_phys * p + tr.lambda_ic * i for d, p, i in zip(gd, gp, gi)]


def autograd_gradients(tr):
    loss = tr.losses()
    return list(torch.autograd.grad(loss, tr.get_params_of_model())), loss

print("Relative error ||g_hand - g_auto|| / ||g_auto|| at initialisation")
print(f"{'param':>6} {'float32':>10} {'float64':>10}")
rel = {}
for dtype in [torch.float32, torch.float64]:
    tr = make_trainer(dtype)
    g_hand = hand_gradients(tr)
    g_auto, _ = autograd_gradients(tr)
    rel[dtype] = [((h - a).norm() / a.norm()).item() for h, a in zip(g_hand, g_auto)]
for n, r32, r64 in zip(names, rel[torch.float32], rel[torch.float64]):
    print(f"{n:>6} {r32:10.1e} {r64:10.1e}")


def train(tr, use_autograd):
    train_loss, val_loss = [], []
    start = perf_counter()
    for _ in tqdm(range(num_epochs), desc="autograd" if use_autograd else "hand-derived"):
        if use_autograd:
            grads, loss = autograd_gradients(tr)
            for p, g in zip(tr.get_params_of_model(), grads):
                p.grad = g
            tr.optimizer.step()
            train_loss.append(loss.item())
        else:
            train_loss.append(tr.train_no_grad())
        val_loss.append(tr.validation())
    seconds = perf_counter() - start
    with torch.no_grad():
        preds = tr.model(torch.tensor(t_test, dtype=torch.float32).reshape(-1, 1)).numpy().ravel()
    return dict(train=np.array(train_loss), val=np.array(val_loss), preds=preds, seconds=seconds)


runs = {"hand-derived": train(make_trainer(), use_autograd=False),
        "autograd": train(make_trainer(), use_autograd=True)}

print(f"\n{'':14s} {'final train':>12} {'final val':>10} {'max |err|':>10} {'time [s]':>9}")
for label, r in runs.items():
    print(f"{label:14s} {r['train'][-1]:12.2e} {r['val'][-1]:10.2e} "
          f"{np.abs(r['preds'] - true).max():10.4f} {r['seconds']:9.1f}")
h, a = runs["hand-derived"], runs["autograd"]
print(f"max |difference| between the two predictions: {np.abs(h['preds'] - a['preds']).max():.1e}")
first_div = np.argmax(np.abs(h["train"] - a["train"]) / a["train"] > 1e-3)
print(f"loss curves first differ by more than 0.1% at epoch {first_div}")

out_dir = Path(__file__).resolve().parent / "figures"
out_dir.mkdir(exist_ok=True)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for label, style in [("hand-derived", "-"), ("autograd", "--")]:
    axes[0].semilogy(runs[label]["train"], style, label=label)
    axes[1].semilogy(runs[label]["val"], style, label=label)
axes[0].set_title("Training loss (weighted total)")
axes[1].set_title("Validation MSE on (0.5, 1)")
for ax in axes[:2]:
    ax.set_xlabel("epoch")
    ax.legend()

axes[2].plot(t_test, true, label="Closed form")
axes[2].plot(t_test, h["preds"], "-", label="Hand-derived")
axes[2].plot(t_test, a["preds"], "--", label="Autograd")
axes[2].scatter(inputs, targets, c="k", s=15, label="Data")
axes[2].set_title("Inference on t ∈ (0, 1)")
axes[2].set_xlabel("t")
axes[2].set_ylim(-1.1, 1.1)
axes[2].legend(loc="lower right")
fig.suptitle(f"Task 2.6: hand-derived vs autograd gradients (λ_phys = {lmb_phs}, λ_IC = {lmb_ic})")
fig.tight_layout()
fig.savefig(out_dir / "Task_2_6_comparison.png", dpi=200)
plt.show()
