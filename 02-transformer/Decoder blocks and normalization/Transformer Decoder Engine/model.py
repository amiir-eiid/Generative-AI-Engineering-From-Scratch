from dataclasses import dataclass
import torch 
import torch.nn as nn 
import torch.nn.functional as F
sys.path.insert(0, r"E:\generative-ai-from-scratch\02-transformer\Self-attention and causal mask\Attention Engine From Scratch")
from attention_engine.torch_engine import AttentionEngine


# Model Configrations 

@dataclass(frozen=True)  # to save our model settings and no one can modify it
class config :

    dim: int = 128
    heads: int = 4
    layers: int = 4
    hidden: int = 352
    ffn: str = "swiglu"
    eps: float = 1e-5

    def __post_init__(self):
        if min(self.dim, self.heads, self.layers, self.hidden, self.eps) <= 0:
            raise ValueError("Sizes and epsilon must be positive")
        if self.dim % (2 * self.heads):
            raise ValueError("RoPE needs evenly split, even-sized heads")
        if self.ffn not in ("swiglu", "gelu"):
            raise ValueError("Choose swiglu or gelu")



# RMSNorm Function
class RMSNorm(nn.Module) :
    
    def __init__(self , dim, eps) :
        super().__init__()

        self.weight = nn.Parameter(torch.ones(dim))  #build the learning weights as a parameter to be optimized
        self.eps = eps


    def forward(self, x):
        z = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x  # Numerical Stability
        mean_square = z.square().mean(dim = -1, keepdim =  True)

        return (z * torch.rsqrt(mean_square + self.eps) * self.weight).to(x.dtype)



# FFN & Activation Function
class SwiGLU(nn.Module):
    def __init__(self, d, h):
        super().__init__()

        self.gate = nn.Linear(d , h , bias= False)  # Learn 
        self.up = nn.Linear(d , h , bias= False)    # control 
        self.down = nn.Linear(h , d , bias= False)   # to return the dim to original shape

    def forward(self , x) : 
        return self.down(
            F.silu(self.gate(x)) * self.up(x)
        )



#  Decoder Block
class DecoderBlock(nn.Module):

    def __init__(self, cfg):
        super().__init__()

        d = cfg.dim
        self.norm1 = RMSNorm(d, cfg.eps)
        self.norm2 = RMSNorm(d, cfg.eps)

        self.attention = AttentionEngine(d , cfg.heads, use_rope=True)

        if cfg.ffn == "swiglu":
            self.ffn = SwiGLU(d, cfg.hidden)

        else:
            self.ffn = nn.Sequential(
                nn.Linear(d, 4*d, bias=False),
                nn.GELU(),
                nn.Linear(4*d, d, bias=False)
            )

    def forward(self, x, valid_tokens=None, backend="manual"):
        update = self.attention(self.norm1, causal = True , valid_tokens = valid_tokens , backend = backend)

        # Residual Connection
        x = x + update

        return x + self.ffn(self.norm2(x))



class DecoderStack(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.ModuleList(DecoderBlock(cfg) for _ in range(cfg.layers))
        self.final_norm = RMSNorm(cfg.dim, cfg.eps)

    def forward(self, x, valid_tokens=None, backend="manual"):
        if valid_tokens is not None:
            if valid_tokens.shape != x.shape[:2] or valid_tokens.dtype != torch.bool:
                raise ValueError("Expected boolean valid_tokens with shape (B,T)")
            valid_tokens = valid_tokens.to(x.device)
            # Zero the residual path at padding positions.
            x = x.masked_fill(~valid_tokens.unsqueeze(-1), 0)   #to make the [PAD] to be zero
        for layer in self.layers:
            x = layer(x, valid_tokens, backend)
        x = self.final_norm(x)
        if valid_tokens is not None:
            x = x.masked_fill(~valid_tokens.unsqueeze(-1), 0)
        return x





