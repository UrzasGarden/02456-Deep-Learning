from src import model, train_23, generator
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path

#parameters
hidUnits = 32
lmb_phs = 1e-5

net = model.simple_feed_forward(hiddenUnits=hidUnits)
inputs, targets = generator.generate_dataset().return_data()
inputs_val, targets_val = generator.generate_dataset().return_data(mx=1)
num_epochs = 40000

### Define loss function

trainer = train_23.Trainer(net, "cpu", inputs, targets,inputs_val,targets_val, lambda_phys=lmb_phs)
train_loss, val_loss = trainer.training(num_epochs, autograd=True)
print("final train loss:", train_loss[-1], " final val loss:", val_loss[-1])



### TESTTING
t_test = np.linspace(0, 1, 1000)                

net.eval()
with torch.no_grad():
    preds = [net(torch.tensor([t], device = "cpu", dtype=torch.float32)).item() for t in t_test]

gen = generator.generate_dataset()
true = gen.closed_form(t_test)

plt.ylim(-1.1,1.1)
plt.plot(t_test, true, label="Closed Form Solution")
plt.plot(t_test, preds, "--", label="NN Guess")
plt.scatter(inputs, targets, c="k", label="data points")
plt.title(f"Model Prediction Capabilities after {num_epochs} epochs")
plt.legend()
out_dir = Path(__file__).resolve().parent / "figures"
print(Path(__file__).resolve().parent)
out_dir.mkdir(exist_ok=True)
plt.savefig(out_dir / f"Task_2_3_{num_epochs}_epochs_{hidUnits}_hidden_units_{lmb_phs}_lambda_physics_{1}_lambda_IC.png", dpi=200)
plt.show()