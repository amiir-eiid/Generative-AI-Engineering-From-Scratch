import torch
import torch.nn as nn

import math

from .config import GPTConfig
from .embeddings import InputEmbedding
from .block import DecoderBlock

# Will build GPT Model Class

# 1 - Constructor
class GPT(nn.Module):

    def __init__(self, config: GPTConfig):

        super().__init__()

        self.config = config

        # 2 -  Token and positional embeddings
        self.embedding = InputEmbedding(config)   # The output is : (B, T) → (B, T, 256)

        # 3 - Decoder Stack
        self.blocks = nn.ModuleList([
            DecoderBlock(config)
            for _ in range(config.n_layers)   # In this i will have 4 decoders
        ])

        # 4- Final Layer Normalization due to we used it before but it was pre-norm
        self.final_norm = nn.LayerNorm( config.d_model, eps= config.layer_norm_eps)

        # 5 - Language Modeling Head   - Covert the last hidden state into logits 
        self.lm_head = nn.Linear(
            config.d_model , config.vocab_size ,  bias= False
        )
        
        # General weight initialization
        self.apply(self._init_weights)

        # Depth-aware residual initialization
        self._init_residual_projections()

        # 6 - Weight Tying : # Share input and output embedding weights

        if config.weight_tying:
            self.lm_head.weight = ( self.embedding.token_embedding.weight)


    # Frist Weight Initiallization
    @staticmethod
    def _init_weights(module):

        if isinstance(module, nn.Linear):  # its ask if i have object like this that i have ?

            nn.init.normal_(module.weight, mean=0.0, std=0.02)   # fill the tensor with random samples from Normal Distribution

            # Check Bias
            if module.bias is not None:

                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):

            nn.init.normal_(module.weight, mean=0.0, std=0.02)

        elif isinstance(module, nn.LayerNorm):

            if module.weight is not None:

                nn.init.ones_(module.weight)

            if module.bias is not None:

                nn.init.zeros_(module.bias)


    def _init_residual_projections(self):

        residual_std = 0.02 / math.sqrt(2 * self.config.n_layers)

        for block in self.blocks:

            nn.init.normal_(block.attention.out_proj.weight, mean=0.0, std=residual_std)

            nn.init.normal_(block.ffn.net[2].weight, mean=0.0, std=residual_std)



    # Forward Pass
    def forward(self, input_ids: torch.Tensor, *, last_token_only = False) -> torch.Tensor:

        if input_ids.ndim != 2:

            raise ValueError("Expected input_ids with shape (batch, sequence)")

        if input_ids.dtype != torch.long:

            raise TypeError("input_ids must have dtype torch.long")

        B, T = input_ids.shape

        if B == 0 or T == 0:

            raise ValueError("Input cannot be empty")

        if T > self.config.context_size:

            raise ValueError(
                f"Sequence length {T} exceeds "
                f"context size {self.config.context_size}"
            )

        # Embeddings
        x = self.embedding(input_ids)

        # Transformer decoder stack
        for block in self.blocks:

            x = block(x)

        # Optional inference optimization : To Help us get the Logit for the last Position Only
        if last_token_only:

            x = x[:, -1:, :]

        # Final normalization
        x = self.final_norm(x)
        
        # Raw vocabulary logits
        logits = self.lm_head(x)

        return logits


   


   