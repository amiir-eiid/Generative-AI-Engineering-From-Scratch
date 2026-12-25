# Validation loss, perplexity and early stopping

[Perplexity.py](Perplexity.py) runs inference on batches of inputs and targets. It sums cross-entropy and counts targets other than -100. Dividing once at the end weights each valid token equally, even when batches have different amounts of padding. The function restores the original training mode and rejects an empty evaluation.

```python
from EarlyStopping import EarlyStopping
from Perplexity import evaluate_perplexity

# Create once before the training loop
stopper = EarlyStopping(patience=3, min_delta=0.01)

# After each validation interval with a PyTorch model and loader
metrics = evaluate_perplexity(model, val_loader, device)
stopper.step(metrics["loss"])
if stopper.should_stop:
    print("Stop training")
```

[EarlyStopping.py](EarlyStopping.py) resets the counter when loss falls below the previous best minus min_delta. With the settings above, losses 2.0, 1.995, 1.994 and 1.993 trigger stopping because none of the last three values clears the threshold. Save the best weights separately.

[Back to 03 - Training Language Models](../)
