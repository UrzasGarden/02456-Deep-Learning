from src import model, train, generator
import numpy as np
import torch
import matplotlib.pyplot as plt



net = model.simple_feed_forward()

inputs, targets = generator.generate_dataset().return_data()
num_epochs = 100000

train_loss, val_loss = train.Trainer(net, "cpu",inputs,targets).training(num_epochs)
print("final train loss:", train_loss[-1], " final val loss:", val_loss[-1])



### TESTTING
t_test = np.linspace(0, 1, 1000)                

net.eval()
with torch.no_grad():
    preds = [net(torch.tensor([t], device = "cpu", dtype=torch.float32)).item() for t in t_test]

gen = generator.generate_dataset()
true = gen.closed_form(t_test)

plt.plot(t_test, true, label="Closed Form Solution")
plt.plot(t_test, preds, "--", label="NN Guess")
plt.scatter(inputs, targets, c="k", label="data points")
plt.title(f"Model Prediction Capabilities after {num_epochs} epochs")
plt.legend()
plt.show()