import torch.nn as nn
import torch
from tqdm import tqdm


class Trainer:
    def __init__(self, model, device, inp, tar, inp_val=None, tar_val=None, loss_fn=None):
        self.model = model.to(device)
        self.device = device
        self.loss_fn = loss_fn or nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-2)
        self.combine = list(zip(inp,tar))
        if inp_val==None and tar_val==None:
            self.train_loader, self.val_loader = self.combine[0:5], self.combine[5:10]
        else:   
            self.val_loader = [(inp_val, tar_val)]
            self.train_loader = [(inp,tar)]
        self.training_loss, self.validation_loss = [], []

    def to_tensor(self, value):
            return torch.tensor([value], device=self.device, dtype=torch.float32)

    def train(self):
        self.model.train()
        epoch_training_loss = 0.0
        for x, y in self.train_loader:
            if len(self.train_loader)==len(self.combine[0:5]):
                x, y = self.to_tensor(x), self.to_tensor(y)

            outputs = self.model(x)
            loss = self.loss_fn(outputs, y)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            # Update loss
            epoch_training_loss += loss.item()
        return epoch_training_loss / len(self.train_loader)

    def validation(self):
            self.model.eval()
            epoch_validation_loss = 0.0
            with torch.no_grad():
                for x, y in self.val_loader:
                    if len(self.train_loader)==len(self.combine[0:5]):
                        x, y = self.to_tensor(x), self.to_tensor(y)
                    epoch_validation_loss += self.loss_fn(self.model(x), y).item()
            return epoch_validation_loss / len(self.val_loader)

    def training(self, num_epoch):
        for epoch in tqdm(range(num_epoch)):
            self.training_loss.append(self.train())
            self.validation_loss.append(self.validation())
            if epoch % 10000 == 0:
                print("Epoch %i / %i, "
                "Train Cost: %0.3f"
                "\tValidation Cost: %0.3f" % (epoch, num_epoch, 
                                        self.training_loss[-1],
                                        self.validation_loss[-1]))
        return self.training_loss, self.validation_loss

    def get_params_of_model(self):
         #task 2.3
         return self.model.hidden_layer.weight, self.model.hidden_layer.bias, self.model.out.weight, self.model.out.bias

    