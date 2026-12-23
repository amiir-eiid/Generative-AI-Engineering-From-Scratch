from pathlib import Path
from datasets import load_dataset


dataset = load_dataset(
    "roneneldan/TinyStories",
    split="train",
    streaming=True
)

output_path = Path("data/raw/corpus.txt")
output_path.parent.mkdir(parents=True, exist_ok=True)

num_samples = 2000

with output_path.open("x", encoding="utf-8") as file:

    for sample in dataset.take(num_samples):

        text = sample["text"].strip()

        if text:
            file.write(text + "\n\n")


print(f"Dataset saved to: {output_path}")

print(
    f"File size: "
    f"{output_path.stat().st_size / 1024**2:.2f} MB"
)