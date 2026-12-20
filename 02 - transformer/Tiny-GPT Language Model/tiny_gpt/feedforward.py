import torch
import torch.nn as nn

from .config import GPTConfig

class FeedForward(nn.Module):

    def __init__(self, config: GPTConfig):

        super().__init__()


        self.net = nn.Sequential(   # Move the this arrange

            nn.Linear(config.d_model , config.d_ff , bias= config.bias),

            nn.GELU(),  # Our Activation Function

            nn.Linear(config.d_ff , config.d_model , bias= config.bias),

            nn.Dropout(config.dropout)
        )


    def forward(self, x: torch.Tensor):

        return self.net(x)