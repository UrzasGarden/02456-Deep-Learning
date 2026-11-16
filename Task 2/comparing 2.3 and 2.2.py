from src import model, train_23, generator, train
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path

#parameters
hidUnits = 64
lmb_phs = 1e-5
lmb_ic = 1

net_23 = model.simple_feed_forward(hiddenUnits=hidUnits)
net_22 = model.simple_feed_forward(hiddenUnits=hidUnits)


inputs, targets = generator.generate_dataset().return_data()
inputs_val, targets_val = generator.generate_dataset().return_data(mn=0.5, mx=1, amount=50)
num_epochs = 10000

### Define loss function

trainer = train_23.Trainer(net_23, "cpu", inputs, targets,inputs_val,targets_val, lambda_phys=lmb_phs, lambda_ic=lmb_ic)
train_loss_22, val_loss_22 = train.Trainer(net_22, "cpu",inputs,targets,inputs_val,targets_val).training(num_epochs)

train_loss_23, val_loss_23 = trainer.training(num_epochs, autograd=False)
print("(task 2.3) final val loss:", val_loss_23[-1])
print("(task 2.2) final val loss:", val_loss_22[-1])



### TESTTING
t_test = np.linspace(0, 1, 1000)                

net_22.eval(), net_23.eval()
with torch.no_grad():
    preds_23 = [net_23(torch.tensor([t], device = "cpu", dtype=torch.float32)).item() for t in t_test]
    preds_22 = [net_22(torch.tensor([t], device = "cpu", dtype=torch.float32)).item() for t in t_test]

gen = generator.generate_dataset()
true = gen.closed_form(t_test)

plt.ylim(-1.1,1.1)
plt.plot(t_test, true, label="Closed Form Solution")
plt.plot(t_test, preds_23, "--", label="PINN Guess")
plt.plot(t_test, preds_22, "--", label="NN Guess")
plt.scatter(inputs, targets, c="k", label="data points")
plt.title(f"Model Prediction Capabilities after {num_epochs} epochs")
plt.legend()
out_dir = Path(__file__).resolve().parent / "figures"
print(Path(__file__).resolve().parent)
out_dir.mkdir(exist_ok=True)
plt.savefig(out_dir / f"Task_2_3_22_{num_epochs}_epochs_{hidUnits}_hidden_units_{lmb_phs}_lambda_physics_{1}_lambda_IC.png", dpi=200)
plt.show()

