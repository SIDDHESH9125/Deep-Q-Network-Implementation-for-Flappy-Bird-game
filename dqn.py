import torch
import torch.nn as nn

class DQN(nn.Module):
    def __init__(self,state_dim=12,action_dim=2,hidd_dim=256):
        super(DQN,self).__init__()

        self.model=nn.Sequential(
            nn.Linear(state_dim,hidd_dim),
            nn.ReLU(),
            nn.Linear(hidd_dim,action_dim)
        )
    def forward(self,x):
        return self.model(x)    