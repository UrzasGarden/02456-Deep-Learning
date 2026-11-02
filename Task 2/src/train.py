import torch.nn as nn
import torch



class Trainer:
    def __init__(self, model, device, inp, tar):
        self.input = inp
        self.model = model
        self.device = device
        self.combine = list(zip(inp,tar))
        self.val_loader = self.combine[0:5]
        self.train_loader = self.combine[5:10]
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        self.training_loss = []
        self.validation_loss = []


    def train(self):
        for inputs, targets in self.train_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            outputs = self.model(inputs)
            loss = nn.CrossEntropyLoss(outputs, targets)

            self.optimizer.zero_grad()
            loss.backward()
            
            # Take one optimizer step using the gradients computed in the previous step.
            self.optimizer.step()
            
            # Update loss
            epoch_training_loss += loss.detach().numpy()
        return epoch_training_loss

    def validation(self):
            for inputs, targets in self.val_loader:
    
                # Forward pass
                # YOUR CODE HERE!
                outputs = self.model(inputs)
                
                # Compute loss
                # YOUR CODE HERE!
                loss = nn.CrossEntropyLoss(outputs, targets)
                
                # Update loss
                epoch_validation_loss += loss.detach().numpy()  
            return epoch_validation_loss


    def training(self, num_epoch):
        for i in range(num_epoch):
            epoch_training_loss = 0
            epoch_validation_loss = 0
            self.model.train()
            epoch_training_loss = self.train()
            self.model.eval()
            epoch_validation_loss = self.validation()
            self.training_loss.append(self.epoch_training_loss/len(self.train_loader))
            self.validation_loss.append(self.epoch_validation_loss/len(self.val_loader))
        