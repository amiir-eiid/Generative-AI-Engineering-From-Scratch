"""Track the minimum validation loss and consecutive non-improving epochs."""
import math


class EarlyStopping:
    def __init__(self, patience: int = 2):
        if type(patience) is not int or patience < 1:
            raise ValueError("Patience must be a positive integer")
        self.patience = patience
        self.best_val_loss = float("inf")
        self.best_epoch = None
        self.bad_epochs = 0
        self.should_stop = False
        self.last_epoch = 0

    def step(self, val_loss: float, epoch: int) -> bool:
        if self.should_stop:
            raise RuntimeError("Training has already stopped")
        if type(epoch) is not int or epoch != self.last_epoch + 1:
            raise ValueError("Expected the next consecutive epoch")
        if not math.isfinite(val_loss) or val_loss < 0:
            raise ValueError("Validation loss must be finite and nonnegative")

        improved = val_loss < self.best_val_loss
        if improved:
            self.best_val_loss = float(val_loss)
            self.best_epoch = epoch
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1

        self.last_epoch = epoch
        self.should_stop = self.bad_epochs >= self.patience
        return improved

    def state_dict(self) -> dict:
        return {
            "patience": self.patience,
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
            "bad_epochs": self.bad_epochs,
            "should_stop": self.should_stop,
            "last_epoch": self.last_epoch,
        }

    def load_state_dict(self, state: dict) -> None:
        if state["patience"] != self.patience:
            raise ValueError("Patience mismatch")
        best = state["best_val_loss"]
        epoch = state["best_epoch"]
        bad = state["bad_epochs"]
        stop = state["should_stop"]
        last = state["last_epoch"]

        if (type(last) is not int or last < 0
                or type(bad) is not int or not 0 <= bad <= self.patience
                or type(stop) is not bool or stop != (bad >= self.patience)):
            raise ValueError("Invalid early stopping state")

        if last == 0:
            if epoch is not None or best != float("inf") or bad != 0:
                raise ValueError("Invalid initial early stopping state")
        elif (type(epoch) is not int or not 1 <= epoch <= last
              or not math.isfinite(best) or best < 0 or last - epoch != bad):
            raise ValueError("Invalid best epoch or loss")

        self.best_val_loss = best
        self.best_epoch = epoch
        self.bad_epochs = bad
        self.should_stop = stop
        self.last_epoch = last
