import torch
from model import Config, DecoderStack


@torch.inference_mode()
def compare():
    torch.manual_seed(11)
    x = torch.randn(2, 10, 128)
    for kind in ("gelu", "swiglu"):
        model = DecoderStack(Config(ffn=kind)).eval()
        y = model(x)
        changed = x.clone()
        changed[:, 6:] = torch.randn_like(changed[:, 6:])
        other = model(changed)
        prefix_delta = (y[:, :6] - other[:, :6]).abs().max().item()
        suffix_delta = (y[:, 6:] - other[:, 6:]).abs().max().item()
        count = sum(p.numel() for p in model.parameters())
        size = sum(p.numel()*p.element_size() for p in model.parameters())
        print(kind, tuple(y.shape), f"{count:,} weights, {size/2**20:.3f} MiB")
        print(f"Max change: prefix={prefix_delta:.6g}, suffix={suffix_delta:.6g}")


if __name__ == "__main__":
    compare()
