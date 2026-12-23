import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GPTConfig


class CausalSelfAttention(nn.Module):

    def __init__(self, config: GPTConfig):

        super().__init__()

        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim

        # QKV Projection
        self.qkv_proj = nn.Linear(
            config.d_model ,
            3 * config.d_model ,
            bias = config.bias
        )

        # Output Projection
        self.out_proj = nn.Linear(
            config.d_model,
            config.d_model,
            bias=config.bias
        )

        # Dropout
        self.attn_dropout = nn.Dropout(config.dropout)  # with the weights inside before softmax

        self.resid_dropout = nn.Dropout( config.dropout) # with output from the attention before the residual connection

        #Mask
        mask = torch.tril(torch.ones(
            config.context_size,
            config.context_size,
            dtype = torch.bool
        ))

        self.register_buffer("causal_mask", mask.view(       # To move it with the tensors to the GPU
            1 ,1 , config.context_size , config.context_size
        ) ,
        persistent= False    # will not be saved in the state_dict()
        )

    def forward(self, x: torch.Tensor):

        B, T, D = x.shape

        if T > self.causal_mask.size(-1):
            raise ValueError("Context length exceeded")

        # to be all of it under one linear layer so it will be (2,10,768)
        qkv = self.qkv_proj(x)

        # to split the tensors into 3 Dimensions so every Q,K,V will take (2 , 10 , 256)
        q, k, v = qkv.chunk(3, dim=-1)   

        # to divided it into 4 heads every one take only 64 Dimension so it will be (2 , 10 , 4 , 64)
        q = q.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)  

        k = k.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        v = v.reshape(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        mask = self.causal_mask[:, :, :T, :T]

        scores = scores.masked_fill(~mask,float("-inf"))

        weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(v.dtype)

        weights = self.attn_dropout(weights)

        context = weights @ v

        context = context.transpose(1, 2)

        context = context.contiguous().view(B, T, D)

        output = self.out_proj(context)

        return self.resid_dropout(output)