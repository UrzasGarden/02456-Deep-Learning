from src import model, train_23, generator
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path

# parameters
hidUnits = 32
num_epochs = 10000
lmb_ic = 1
#runs = [0, 1e-6,1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e-0]
runs = np.logspace(-7, 0, 8)
runs = np.insert(runs, 0, 0)

gen = generator.generate_dataset()
inputs, targets = gen.return_data()
inputs_val, targets_val = gen.return_data(mn=0.5, mx=1, amount=50)
t_test = np.linspace(0, 1, 1000)
true = gen.closed_form(t_test)


def loss_terms(trainer):
    with torch.no_grad():
        y_d, _, _ = trainer.model_derivatives(trainer.x_data)
        y_p, dy_p, d2y_p = trainer.model_derivatives(trainer.x_phys)
        y_i, dy_i, _ = trainer.model_derivatives(trainer.x_ic)
        L_data = ((y_d - trainer.y_data)**2).mean().item()
        r = d2y_p + trainer.mu / trainer.m * dy_p + trainer.k / trainer.m * y_p
        L_phys = (r**2).mean().item()
        L_ic = ((y_i - trainer.x0)**2 + (dy_i - trainer.dx0)**2).sum().item()
    return L_data, L_phys, L_ic


results = {}
for lmb_phs in runs:
    torch.manual_seed(0)
    net = model.simple_feed_forward(hiddenUnits=hidUnits)
    lmb_ic_run = 0.0 if lmb_phs == 0 else lmb_ic #Just to ensure our ics are 0 as no physics is a plain data fit!
    trainer = train_23.Trainer(net, "cpu", inputs, targets, inputs_val, targets_val,
                               lambda_phys=lmb_phs, lambda_ic=lmb_ic_run)
    train_loss, val_loss = trainer.training(num_epochs, autograd=None)

    with torch.no_grad():
        preds = net(torch.tensor(t_test, dtype=torch.float32).reshape(-1, 1)).numpy().ravel()
    results[lmb_phs] = dict(train=train_loss, val=val_loss, preds=preds, terms=loss_terms(trainer))

# table of final losses
print(f"\n{'run'} {'L_data'} {'L_phys'} {'L_IC'} {'val MSE (0.5, 1)'} {'max |err|'}")
for label, r in results.items():
    err = np.abs(r["preds"] - true).max()
    print(f"{label:10.2e} {r['terms'][0]:10.2e} {r['terms'][1]:10.2e} {r['terms'][2]:10.2e} {r['val'][-1]:16.2e} {err:10.3f}")

out_dir = Path(__file__).resolve().parent / "figures"
out_dir.mkdir(exist_ok=True)

fig, axes = plt.subplots(1, 1, figsize=(10, 7), sharex=True, sharey=True)
axes.plot(t_test, true, label="Closed form")
for label,r in results.items():
    axes.plot(t_test, r["preds"], "--", label=f"Network at lambda_phys = {label:.1e}")
axes.scatter(inputs, targets, c="k", s=15, label="Data")
axes.axvline(0.5, color="grey", lw=0.8, ls=":")
axes.set_ylim(-1.1, 1.1)
axes.set_xlabel("t", fontsize=16)
axes.tick_params(axis="both", labelsize=14)
fig.suptitle(f"Task 2.5: Predictions after {num_epochs} epochs (analytical gradients)")
fig.legend(loc="outside right upper")
fig.tight_layout()
fig.savefig(out_dir / "Task_2_5_predictions.png", dpi=200)
plt.show()

# I'm only plotting the weak and strong regularization, it's too many functions otherwise

fig, axes = plt.subplots(1, 1, figsize=(10, 7), sharex=True, sharey=True)
axes.plot(t_test, true, label="Closed form")
for lmb, name in [(1e-5, "weak"), (1e-2, "strong")]:
    lmb = min(results, key=lambda l: abs(l-lmb))
    axes.plot(t_test, results[lmb]["preds"], "--", label=f"{name}: lambda_phys = {lmb:.1e}")
axes.scatter(inputs, targets, c="k", s=15, label="Data")
axes.axvline(0.5, color="grey", lw=0.8, ls=":")
axes.set_ylim(-1.1, 1.1)
axes.set_xlabel("t", fontsize=16)
axes.tick_params(axis="both", labelsize=14)
fig.suptitle(f"Task 2.5: Predictions after {num_epochs} epochs (analytical gradients)")
fig.legend(loc="outside right upper")
fig.tight_layout()
fig.savefig(out_dir / "Task_2_5_predictions_weak_strong.png", dpi=200)
plt.show()

# losses
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
for label, r in results.items():
    axes[0].semilogy(r["train"], label=label)
    axes[1].semilogy(r["val"], label=label)
axes[0].set_title("Training loss (weighted total)"); axes[1].set_title("Validation MSE on (0.5, 1)")
for ax in axes: ax.set_xlabel("epoch")
axes[1].legend()
fig.tight_layout()
fig.savefig(out_dir / "Task_2_5_losses.png", dpi=200)
plt.show()
