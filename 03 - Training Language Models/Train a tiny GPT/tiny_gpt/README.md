# Train a tiny GPT / tiny_gpt

Start with config.py and model.py. Follow token IDs through embeddings.py, block.py and the output projection. Inside each block, attention.py mixes information across positions and feedforward.py transforms each position. generation.py feeds selected tokens back into the model.

For training, follow lm_data.py into trainer.py. The optimizer and scheduler control updates. Evaluation and metrics track validation performance, while early stopping and checkpointing govern when to stop and what state to retain.

[Back to Train a tiny GPT](../)

## Explore

- [__init__.py](__init__.py)
- [attention.py](attention.py)
- [block.py](block.py)
- [checkpoint.py](checkpoint.py)
- [config.py](config.py)
- [early_stopping.py](early_stopping.py)
- [embeddings.py](embeddings.py)
- [evaluation.py](evaluation.py)
- [feedforward.py](feedforward.py)
- [generation.py](generation.py)
- [lm_data.py](lm_data.py)
- [metrics.py](metrics.py)
- [model.py](model.py)
- [optimizer.py](optimizer.py)
- [scheduler.py](scheduler.py)
- [trainer.py](trainer.py)
- [training_config.py](training_config.py)
