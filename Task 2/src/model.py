import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.nn.init as init

class simple_feed_forward(nn.Module):
    def __init__(self, hiddenUnits = 3):
        super().__init__()
        self.hidden_layer = nn.Linear(1, hiddenUnits)
        self.activation = nn.Tanh() 
        self.out = nn.Linear(hiddenUnits, 1)
        #self.W_1 = nn.Parameter(init.kaiming_normal_(torch.Tensor(3, 1)))
        #self.b_1 = nn.Parameter(init.constant_(torch.Tensor(3), 0))
        
        
    def forward(self, x):
        x = self.hidden_layer(x)#, self.W_1, self.b_1)
        x = self.activation(x)
        x = self.out(x)
        
        return x
    
    