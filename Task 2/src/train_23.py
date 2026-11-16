import torch.nn as nn
import torch
from tqdm import tqdm


class Trainer:
    def __init__(self, model, device, inp, tar, inp_val=None, tar_val=None, lambda_phys = 1, lambda_ic = 1):
        self.model = model.to(device)
        self.device = device
        self.m, self.mu, self.k = 1, 5, 500
        self.x0, self.dx0 = 1, 0
        self.lambda_phys, self.lambda_ic = lambda_phys, lambda_ic
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-2)
        #self.optimizer = torch.optim.LBFGS(self.model.parameters(), lr=1e-2)
        self.combine = list(zip(inp,tar))
        if inp_val==None and tar_val==None:
            self.train_loader, self.val_loader = self.combine[0:5], self.combine[5:10]
        else:   
            self.val_loader = list(zip(inp_val, tar_val))
            self.train_loader = [(inp,tar)]
        self.training_loss, self.validation_loss = [], []
        self.loss_fn = nn.MSELoss()
        self.x_data = inp.reshape(-1, 1)
        self.y_data = tar.reshape(-1, 1)
        self.x_phys = torch.linspace(0, 1, 100, device=device).reshape(-1, 1)   # collocation points
        self.x_ic   = torch.zeros(1, 1, device=device)

    def to_tensor(self, value):
            return torch.tensor([value], device=self.device, dtype=torch.float32)

    def model_derivatives(self,x):
        w1 = self.model.hidden_layer.weight
        b1 = self.model.hidden_layer.bias
        w2 = self.model.out.weight
        b2 = self.model.out.bias

        inside_tanh = x @ w1.T + b1
        tanh = torch.tanh(inside_tanh)
        term = 1 - tanh**2

        y = tanh @ w2.T + b2
        dy = (term * w1.T) @ w2.T

        d2y = -2*(term * tanh * w1.T**2) @ w2.T
        return y, dy, d2y

    def losses(self):
        #for task 2.3
        y_data, _, _ = self.model_derivatives(self.x_data)
        y_phys, dy_phys, d2y_phys = self.model_derivatives(self.x_phys)

        y_ic, dy_ic, _ = self.model_derivatives(self.x_ic)

        data = y_data - self.y_data
        L_data = (data**2).mean()

        phys = d2y_phys + (self.mu / self.m) * dy_phys + (self.k / self.m) * y_phys
        L_phys = (phys**2).mean()

        error_x0 = y_ic - self.x0
        error_dx0 = dy_ic - self.dx0
        L_ic = (error_x0**2 + error_dx0**2).sum()

        return L_data + self.lambda_phys*L_phys + self.lambda_ic*L_ic

    def gradients(self, x):
        w1 = self.model.hidden_layer.weight
        b1 = self.model.hidden_layer.bias
        w2 = self.model.out.weight
        b2 = self.model.out.bias

        inside_tanh = x @ w1.T + b1
        tanh = torch.tanh(inside_tanh)
        term = 1-tanh**2

        loss_ic_w1 = 2*(tanh @ w2.T + b2 - self.x0)*tanh + 2*((term * w1.T) @ w2.T)*w1.T*term
        loss_ic_w1 = loss_ic_w1.mean()
        loss_ic_w2 = (tanh)+term@w1.T
        loss_ic_w2 = loss_ic_w2.mean()



        return

    def closure(self):
        self.optimizer.zero_grad()
        loss = self.losses()
        loss.backward()
        return loss

        
    def train(self):
            self.model.train()
            epoch_training_loss = 0.0
            for x, y in self.train_loader:
                if len(self.train_loader)==len(self.combine[0:5]):
                    x, y = self.to_tensor(x), self.to_tensor(y)

                # loss = self.losses()

                # self.optimizer.zero_grad()
                # loss.backward()
                # self.optimizer.step()
                loss = self.optimizer.step(closure=self.closure)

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

    def training(self, num_epoch, autograd=None):
        for epoch in tqdm(range(num_epoch)):
            if autograd != None:
                self.training_loss.append(self.train())
            else:
                 raise("not implemented")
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

    