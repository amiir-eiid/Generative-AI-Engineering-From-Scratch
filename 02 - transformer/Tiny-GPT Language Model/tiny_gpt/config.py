from dataclasses import dataclass

# Build Our Model Configration
@dataclass(frozen=True)  # to save our Settings
class GPTConfig:

    vocab_size: int = 8192
    context_size: int = 256
    d_model: int = 256

    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 1024   #(d_model * n_heads) 

    dropout: float = 0.1
    bias: bool = False
    weight_tying: bool = True
    layer_norm_eps: float = 1e-5



    def __post_init__(self):

        dimensions = {
            "vocab_size": self.vocab_size,
            "context_size": self.context_size,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "d_ff": self.d_ff
        }

        for name, value in dimensions.items():

            if type(value) is not int or value <= 0:

                raise ValueError(f"{name} must be a positive integer")

        if self.d_model % self.n_heads != 0:

            raise ValueError("d_model must be divisible by n_heads")

        if not 0.0 <= self.dropout < 1.0:

            raise ValueError("Dropout must be in [0, 1)")

        if not 0 < self.layer_norm_eps < float("inf"):

            raise ValueError("LayerNorm epsilon must be positive and finite")

    @property
    def head_dim(self) -> int:

        return self.d_model // self.n_heads
