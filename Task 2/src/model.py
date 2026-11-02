import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.nn.init as init

class simple_feed_forward(nn.Module):
    def __init__(self):
        super().__init__()
        self.activation = nn.Tanh 
        self.W_1 = nn.Parameter(init.kaiming_normal_(torch.Tensor(3, 1)))
        self.b_1 = nn.Parameter(init.constant_(torch.Tensor(3), 0))
        
        
    def forward(self, x):
        x = F.linear(x, self.W_1, self.b_1)
        x = self.activation(x)
        
        return x
    
    