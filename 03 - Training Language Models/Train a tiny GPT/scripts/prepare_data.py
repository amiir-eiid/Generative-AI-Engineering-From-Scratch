"""Split a UTF-8 corpus, fit byte-level BPE on train only, and write uint16 IDs."""
import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def prepare_data(input_path, output_dir, *, vocab_size=8192, val_fraction=0.1,
                 context_size=256, min_frequency=2):
    if not 259 <= vocab_size <= 65536:
        raise ValueError("vocab_size must be between 259 and 65536")
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    if context_size < 1 or min_frequency < 1:
        raise ValueError("context_size and min_frequency must be positive")
    input_path, output_dir = Path(input_path), Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    corpus = input_path.read_text(encoding="utf-8")
    boundary = int(len(corpus) * (1 - val_fraction))
    train_text, val_text = corpus[:boundary], corpus[boundary:]
    if not train_text.strip() or not val_text.strip():
        raise ValueError("Both splits must contain nonempty text")

    tokenizer = Tokenizer(models.BPE(unk_token="<UNK>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=min_frequency,
        special_tokens=["<PAD>", "<UNK>", "<EOS>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator([train_text], trainer=trainer)
    eos_id = tokenizer.token_to_id("<EOS>")
    train_ids = tokenizer.encode(train_text).ids + [eos_id]
    val_ids = tokenizer.encode(val_text).ids + [eos_id]
    for name, ids in (("train", train_ids), ("val", val_ids)):
        if len(ids) < context_size + 1:
            raise ValueError(f"{name} has {len(ids)} tokens; need {context_size + 1}. "
                             "Use more text or adjust the split.")
        if min(ids) < 0 or max(ids) > 65535:
            raise ValueError("Token IDs cannot fit uint16")
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output_dir / "tokenizer.json"))
    np.asarray(train_ids, dtype="<u2").tofile(output_dir / "train.bin")
    np.asarray(val_ids, dtype="<u2").tofile(output_dir / "val.bin")
    metadata = {
        "vocab_size": tokenizer.get_vocab_size(), "dtype": "<u2",
        "train_tokens": len(train_ids), "val_tokens": len(val_ids),
        "train_characters": len(train_text), "val_characters": len(val_text),
        "context_size": context_size, "validation_fraction_requested": val_fraction,
        "split_method": "contiguous characters before fitting tokenizer",
        "eos_id": eos_id, "pad_id": tokenizer.token_to_id("<PAD>"),
        "unk_id": tokenizer.token_to_id("<UNK>"),
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/day16_sample"))
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--context-size", type=int, default=256)
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args(argv)
    metadata = prepare_data(args.input, args.output, vocab_size=args.vocab_size,
                            val_fraction=args.val_fraction, context_size=args.context_size,
                            min_frequency=args.min_frequency)
    print(json.dumps(metadata, indent=2))
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
