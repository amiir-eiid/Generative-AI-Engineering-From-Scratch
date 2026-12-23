import math


class EarlyStopping:

    def __init__(self, patience=3, min_delta=0.0):

        self.patience = patience
        self.min_delta = min_delta

        self.best_score = float("inf")
        self.counter = 0
        self.should_stop = False

    def step(self, val_loss):

        if not math.isfinite(val_loss):
            raise ValueError("Invalid validation loss")

        if val_loss < self.best_score - self.min_delta:

            self.best_score = val_loss
            self.counter = 0

        else:

            self.counter += 1

            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop