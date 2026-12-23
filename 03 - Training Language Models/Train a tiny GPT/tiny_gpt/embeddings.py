import torch
import torch.nn as nn

from .config import GPTConfig


class InputEmbedding(nn.Module) :

    def __init__(self, config: GPTConfig):
        super().__init__()

        # Context Size
        self.context_size = config.context_size

        # Token Embedding (8192 , 256)
        self.token_embedding = nn.Embedding(
            num_embeddings = config.vocab_size ,
            embedding_dim = config.d_model
            )

        # Position Embedding
        self.position_embedding = nn.Embedding(
            num_embeddings= config.context_size ,
            embedding_dim= config.d_model
        ) 

        # Dropout
        self.dropout = nn.Dropout(config.dropout)


    def forward(self , input_ids : torch.tensor) :

        batch_size , seq_len = input_ids.shape

        if seq_len > self.context_size:

            raise ValueError(
                f"Sequence length {seq_len} exceeds "
                f"context size {self.context_size}"
            )

        # Position IDs
        positions = torch.arange(seq_len , device= input_ids.device)

        token_emb = self.token_embedding(input_ids)        

        position_emb = self.position_embedding(positions)

        x = token_emb + position_emb

        return self.dropout(x)