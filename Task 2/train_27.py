import torch.nn as nn
import torch
from tqdm import tqdm

def product_rule(t, f, df, d2f):
    return t**2 * f, 2*t*f + t**2 * df, 2*f + 4*t*df + t**2 * d2f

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
        self.x_val, self.y_val = inp_val.reshape(-1, 1), tar_val.reshape(-1, 1)


    def to_tensor(self, value):
            return torch.tensor([value], device=self.device, dtype=torch.float32)

    def get_params_of_model(self):
         #task 2.3
         return self.model.hidden_layer.weight, self.model.hidden_layer.bias, self.model.out.weight, self.model.out.bias

    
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

    def hard_enforce(self, x):
        y, dy, d2y = self.model_derivatives(x)
        x, dx, d2x = product_rule(x, y, dy, d2y)
        return 1+x, dx, d2x
    
    def predict(self, x):
        with torch.no_grad():
            return self.hard_enforce(x)[0]
        
    def residual(self, x, dx, d2x):
        return d2x + (self.mu / self.m) * dx + (self.k / self.m) * x

    def losses(self):
        #for task 2.3
        y_data, _, _ = self.hard_enforce(self.x_data)
        y_phys, dy_phys, d2y_phys = self.hard_enforce(self.x_phys)
        phys = self.residual(y_phys, dy_phys, d2y_phys)
    
        L_data = ((y_data - self.y_data)**2).mean()
        L_phys = (phys**2).mean()


        return L_data + self.lambda_phys*L_phys

    def data_gradients(self):
        w1, b1, w2, b2 = self.get_params_of_model()
        
        tanh = torch.tanh(self.x_data @ w1.T + b1)
        term = 1 - tanh**2
        
        e = 1+ self.x_data**2 * (tanh @ w2.T + b2) - self.y_data
        
        de_dw1 = self.x_data**2 * (w2 * term * self.x_data)
        de_db1 = self.x_data**2 * (w2 * term)
        de_dw2 = self.x_data**2 * tanh
        de_db2 = self.x_data**2 * 1
        
        gW1 = (2*e*de_dw1).mean(0, keepdim=True).T
        gb1 = (2*e*de_db1).mean(0)
        gW2 = (2*e*de_dw2).mean(0, keepdim=True)
        gb2 = (2*e*de_db2).mean(0)
        return gW1, gb1, gW2, gb2
    
    def phys_gradients(self):
        w1, b1, w2, b2 = self.get_params_of_model()
        
        tanh = torch.tanh(self.x_phys @ w1.T + b1)
        term = 1 - tanh**2
        dterm = -2 * tanh * term
        dg = term * (1 - 3*tanh**2)  
        
        x, dx, d2x = self.hard_enforce(self.x_phys)
        e = self.residual(x, dx, d2x)
        
        def dr(du, du1, du2):
            x1, dx1, d2x1 = product_rule(self.x_phys, du, du1, du2)
            return self.residual(x1, dx1, d2x1)
        
        de_dw1 = dr(w2*term*self.x_phys, w2*(term + w1.T*dterm*self.x_phys), -2 * w2 * (2 * w1.T * tanh * term + w1.T**2 * dg * self.x_phys))
        de_db1 = dr(w2*term, w2*w1.T*dterm, -2 * w2 * w1.T**2 * dg)
        de_dw2 = dr(tanh, term * w1.T, -2 * (term * tanh * w1.T**2))
        de_db2 = dr(1, 0, 0)
        
        
        
        gW1 = (2*e*de_dw1).mean(0, keepdim=True).T
        gb1 = (2*e*de_db1).mean(0)
        gW2 = (2*e*de_dw2).mean(0, keepdim=True)
        gb2 = (2*e*de_db2).mean(0)
        return gW1, gb1, gW2, gb2
        
    def train_no_grad(self):
        self.model.train()
        epoch_training_loss = 0.0
        for x, y in self.train_loader:
            if len(self.train_loader)==len(self.combine[0:5]):
                x, y = self.to_tensor(x), self.to_tensor(y)

            loss = self.losses()
            g_data = self.data_gradients()
            g_phys = self.phys_gradients()

            for param, g_d, g_p in zip(self.model.parameters(), g_data, g_phys):
                param.grad = g_d + self.lambda_phys * g_p
            self.optimizer.step()
            # Update loss
            epoch_training_loss += loss.item()
        return epoch_training_loss / len(self.train_loader)

    def validation(self):
            self.model.eval()
            with torch.no_grad():
                return ((self.hard_enforce(self.x_val)[0] - self.y_val)**2).mean().item()

    def training(self, num_epoch):
        for epoch in tqdm(range(num_epoch)):
            self.training_loss.append(self.train_no_grad())
            self.validation_loss.append(self.validation())
            if epoch % 10000 == 0:
                print("Epoch %i / %i, "
                "Train Cost: %0.3f"
                "\tValidation Cost: %0.3f" % (epoch, num_epoch, 
                                        self.training_loss[-1],
                                        self.validation_loss[-1]))
        return self.training_loss, self.validation_loss

