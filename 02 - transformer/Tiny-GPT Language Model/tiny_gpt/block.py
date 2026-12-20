import torch
import torch.nn as nn

from .config import GPTConfig
from .attention import CausalSelfAttention
from .feedforward import FeedForward

class DecoderBlock(nn.Module):

    def __init__(self, config: GPTConfig):

        super().__init__()

        self.norm1 = nn.LayerNorm(config.d_model , eps= config.layer_norm_eps)   # responsible for the inputs that go to the attention

        self.attention = CausalSelfAttention(config)

        self.norm2 = nn.LayerNorm(config.d_model , eps= config.layer_norm_eps) #  responsible for the inputs that go to the FFN after the output from the attention

        self.ffn = FeedForward(config)


    def forward(self ,x) :

        # Residual Connection   + Pre Norm
        x = x + self.attention(self.norm1(x))

        x = x + self.ffn(self.norm2(x))

        return x