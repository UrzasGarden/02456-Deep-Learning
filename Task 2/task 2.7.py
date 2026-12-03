from src import model, train_23, generator, train_27
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from time import perf_counter
from tqdm import tqdm

hidUnits = 64
num_epochs = 20000
lmb_phs = 1e-5
lmb_ic = 1

gen = generator.generate_dataset()
inputs, targets = gen.return_data()
inputs_val, targets_val = gen.return_data(mn=0.5, mx=1, amount=50)
t_test = np.linspace(0, 1, 1000)
true = gen.closed_form(t_test)
t_test_tensor = torch.tensor(t_test, device="cpu", dtype=torch.float32).reshape(-1, 1)

def make_trainer():
    torch.manual_seed(0)
    net = model.simple_feed_forward(hiddenUnits=hidUnits)
    return net

#soft enforcement (i.e task 2.5)
soft = train_23.Trainer(make_trainer(), "cpu", inputs, targets, inputs_val, targets_val, lambda_phys=lmb_phs, lambda_ic=lmb_ic)
start = perf_counter()
soft.training(num_epochs)
soft_time = perf_counter() - start

#hard enforcement (i.e task 2.7)
hard = train_27.Trainer(make_trainer(), "cpu", inputs, targets, inputs_val, targets_val, lambda_phys=lmb_phs, lambda_ic=lmb_ic)
start = perf_counter()
hard.training(num_epochs)
hard_time = perf_counter() - start

with torch.no_grad():
    x0_s, dx0_s, _ = soft.model_derivatives(torch.zeros(1,1))
    x0_h, dx0_h, _ = hard.hard_enforce(torch.zeros(1,1))
    preds_soft = soft.model(t_test_tensor).cpu().numpy().ravel()
    preds_hard = hard.predict(t_test_tensor).cpu().numpy().ravel()

late = t_test > 0.5
print(f"\n{'':6s} {'|x(0) - 1|':>11} {'|dx/dt(0)|':>11} {'val MSE (last)':>15} "
      f"{'val MSE (median last 1000)':>27} {'max err (0.5,1)':>16} {'time (s)':>10}")
for name, x0, dx0, tr, pred, time in [("soft", x0_s, dx0_s, soft, preds_soft, soft_time),
                                      ("hard", x0_h, dx0_h, hard, preds_hard, hard_time)]:
    val = np.array(tr.validation_loss)
    print(f"{name:6s} {abs(x0.item() - 1):11.1e} {abs(dx0.item()):11.1e} {val[-1]:15.2e} "
          f"{np.median(val[-1000:]):27.2e} {np.abs(pred - true)[late].max():16.4f} {time:10.2f}")

# figures
out_dir = Path(__file__).resolve().parent / "figures"
out_dir.mkdir(exist_ok=True)
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].semilogy(soft.training_loss, label="soft (with L_IC)")
axes[0].semilogy(hard.training_loss, label="hard (no L_IC)")
axes[0].set_title("Training loss (weighted total)")
axes[1].semilogy(soft.validation_loss, label="soft")
axes[1].semilogy(hard.validation_loss, label="hard")
axes[1].set_title("Validation MSE on (0.5, 1)")
for ax in axes[:2]:
    ax.set_xlabel("epoch")
    ax.legend()

axes[2].plot(t_test, true, label="Closed form")
axes[2].plot(t_test, preds_soft, "--", label="Soft IC")
axes[2].plot(t_test, preds_hard, ":", lw=2, label="Hard IC")
axes[2].scatter(inputs, targets, c="k", s=15, label="Data")
axes[2].set_title("Inference on t ∈ (0, 1)")
axes[2].set_xlabel("t")
axes[2].set_ylim(-1.1, 1.1)
axes[2].legend(loc="lower right")
fig.suptitle(f"Task 2.7: soft vs hard initial conditions (λ_phys = {lmb_phs})")
fig.tight_layout()
#fig.savefig(out_dir / "Task_2_7_soft_vs_hard.png", dpi=200)
plt.show()