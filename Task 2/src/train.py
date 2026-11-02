import torch.nn as nn
import torch



class Trainer:
    def __init__(self, model, device, inp, tar):
        self.model = model.to(device)
        self.device = device
        self.loss_fn = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        self.combine = list(zip(inp,tar))
        self.val_loader, self.train_loader = self.combine[0:5], self.combine[5:10]
        self.training_loss, self.validation_loss = [], []

    def to_tensor(self, value):
            return torch.tensor([value], device=self.device)

    def train(self):
        self.model.train()
        epoch_training_loss = 0.0
        for x, y in self.train_loader:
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
                    x, y = self.to_tensor(x), self.to_tensor(y)
                    epoch_validation_loss += self.loss_fn(self.model(x), y).item()
            return epoch_validation_loss / len(self.val_loader)

    def training(self, num_epoch):
        for epoch in range(num_epoch):
            self.training_loss.append(self.train())
            self.validation_loss.append(self.validation())
            if epoch % 10000 == 0:
                print("Epoch %i, "
                "Train Cost: %0.3f"
                "\tValidation Cost: %0.3f" % (epoch, 
                                        self.training_loss[-1],
                                        self.validation_loss[-1]))
        return self.training_loss, self.validation_loss
        