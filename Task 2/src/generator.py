import numpy as np
import torch

class generate_dataset():
    def __init__(self):
        self.m = 1
        self.mu = 5
        self.k = 100
        self.delta = self.mu/(2*self.m)
        self.omega_0 = np.sqrt(self.k)
        self.omega = np.sqrt(self.omega_0**2-self.delta**2)
        self.phi = 1/(np.tan(-self.delta/self.omega))
        self.A = 1/(2*np.cos(self.phi))

    def closed_form(self,x):
        return np.exp(-self.delta*x)*2*self.A*np.cos(self.phi+self.omega*x)


    def return_data(self):
        t = torch.linspace(0,0.5,10).unsqueeze(1)
        return t, self.closed_form(t)