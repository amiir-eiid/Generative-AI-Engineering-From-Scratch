"""Measure forward latency and logits storage with identical inputs."""
import argparse
import statistics
import time

import torch
from tiny_gpt import GPT, GPTConfig


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--runs", type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.length <= 256 or args.runs < 1:
        parser.error("Length must be 1..256 and runs must be positive")
    cuda = args.device == "cuda"
    if cuda and not torch.cuda.is_available():
        parser.error("CUDA unavailable in this Python installation")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = GPT(GPTConfig()).to(args.device).eval()
    x = torch.randint(8192, (2, args.length), device=args.device)
    print(torch.__version__, args.device, "FP32, one CPU thread", x.shape)
    if cuda:
        print(torch.cuda.get_device_name())
    for name, module in model.named_children():
        count = sum(p.numel() for n, p in model.named_parameters() if n.startswith(name + "."))
        print(name, "unique parameters:", count)
    print("Total:", sum(p.numel() for p in model.parameters()))
    print("Parameter bytes:", sum(p.numel()*p.element_size() for p in model.parameters()))
    print("Buffer bytes:", sum(b.numel()*b.element_size() for b in model.buffers()))
    full = model(x)[:, -1:].clone()
    last = model(x, last_token_only=True)
    print("Max difference:", (last-full).abs().max().item())
    torch.testing.assert_close(full, last, atol=1e-3 if cuda else 1e-5, rtol=1e-4)
    del full, last
    times = {False: [], True: []}
    sizes, peaks = {}, {}
    for i in range(3 + args.runs):
        for fast in (bool(i % 2), not bool(i % 2)):
            if cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            y = model(x, last_token_only=fast)
            if cuda:
                torch.cuda.synchronize()
            elapsed = (time.perf_counter()-start)*1000
            if i >= 3:
                times[fast].append(elapsed)
                sizes[fast] = y.numel()*y.element_size()
                if cuda:
                    peaks[fast] = max(peaks.get(fast,0), torch.cuda.max_memory_allocated())
            del y
    for fast, data in times.items():
        print("last_token_only", fast, "runs", len(data), "median ms",
              round(statistics.median(data),3), "logits bytes", sizes[fast])
        if cuda:
            print("Peak allocated tensor bytes", peaks[fast])


if __name__ == "__main__":
    main()
