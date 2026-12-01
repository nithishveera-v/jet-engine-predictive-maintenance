"""PyTorch GRU sequence model for Remaining Useful Life (RUL) prediction."""

from __future__ import annotations

import copy
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_torch_seeds(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_torch_device(device_pref: str = "auto") -> torch.device:
    """Resolve CPU or Apple Silicon MPS device safely."""
    pref = device_pref.lower().strip()
    if pref == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if pref == "mps":
        if not torch.backends.mps.is_available():
            return torch.device("cpu")
        return torch.device("mps")
    return torch.device("cpu")


class GRURULNet(nn.Module):
    """Multi-layer GRU followed by a two-layer regression head."""

    def __init__(
        self,
        input_dim: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout_rate = dropout

        gru_dropout = dropout if num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict scalar RUL from sequence tensor (batch, seq_len, input_dim)."""
        out, _ = self.gru(x)
        last_hidden = out[:, -1, :]
        return self.head(last_hidden).squeeze(-1)


class PyTorchGRUTrainer:
    """Sklearn-style wrapper around GRURULNet with early stopping and checkpoint I/O."""

    def __init__(
        self,
        input_dim: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        lr: float = 1e-3,
        batch_size: int = 256,
        max_epochs: int = 18,
        patience: int = 4,
        rul_cap: int = 125,
        device: str = "auto",
        random_state: int = 42,
    ) -> None:
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.lr = lr
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.rul_cap = rul_cap
        self.device_pref = device
        self.random_state = random_state

        self.device_ = resolve_torch_device(device)
        self.model_: GRURULNet | None = None
        self.best_epoch_: int = max_epochs
        self.best_val_rmse_: float | None = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> PyTorchGRUTrainer:
        """Train GRURULNet with optional validation early stopping."""
        set_torch_seeds(self.random_state)
        self.model_ = GRURULNet(
            input_dim=self.input_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
        ).to(self.device_)

        train_ds = TensorDataset(
            torch.from_numpy(np.ascontiguousarray(X_train, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.float32)),
        )
        generator = torch.Generator().manual_seed(self.random_state)
        train_loader = DataLoader(
            train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
        )

        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(self.max_epochs, 1)
        )
        criterion = nn.SmoothL1Loss(beta=5.0)

        best_state = copy.deepcopy(self.model_.state_dict())
        best_val_rmse = float("inf")
        best_epoch = self.max_epochs
        stale_epochs = 0

        for epoch in range(1, self.max_epochs + 1):
            self.model_.train()
            for xb, yb in train_loader:
                xb = xb.to(self.device_)
                yb = yb.to(self.device_)
                optimizer.zero_grad(set_to_none=True)
                preds = self.model_(xb)
                loss = criterion(preds, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), max_norm=2.0)
                optimizer.step()
            scheduler.step()

            if X_val is not None and y_val is not None:
                val_preds = self.predict(X_val)
                val_rmse = float(np.sqrt(np.mean((val_preds - y_val) ** 2)))
                if val_rmse < best_val_rmse - 1e-4:
                    best_val_rmse = val_rmse
                    best_epoch = epoch
                    best_state = copy.deepcopy(self.model_.state_dict())
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                    if stale_epochs >= self.patience:
                        break

        if X_val is not None and y_val is not None:
            self.model_.load_state_dict(best_state)
            self.best_epoch_ = best_epoch
            self.best_val_rmse_ = best_val_rmse
        else:
            self.best_epoch_ = self.max_epochs
            self.best_val_rmse_ = None

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Run batched inference and clip RUL predictions to [0, rul_cap]."""
        if self.model_ is None:
            raise RuntimeError("PyTorchGRUTrainer must be fitted before calling predict.")

        self.model_.eval()
        X_arr = np.ascontiguousarray(X, dtype=np.float32)
        preds_list: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(X_arr), max(self.batch_size * 2, 512)):
                xb = torch.from_numpy(X_arr[start : start + max(self.batch_size * 2, 512)]).to(
                    self.device_
                )
                out = self.model_(xb).detach().cpu().numpy()
                preds_list.append(out)

        preds = np.concatenate(preds_list, axis=0).astype("float64")
        return np.clip(preds, 0.0, float(self.rul_cap))

    def save(self, path: str | Path) -> Path:
        """Save model weights and architecture metadata to a .pt file."""
        if self.model_ is None:
            raise RuntimeError("Cannot save an unfitted PyTorchGRUTrainer.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": self.model_.cpu().state_dict(),
            "init_kwargs": {
                "input_dim": self.input_dim,
                "hidden_size": self.hidden_size,
                "num_layers": self.num_layers,
                "dropout": self.dropout,
                "lr": self.lr,
                "batch_size": self.batch_size,
                "max_epochs": self.max_epochs,
                "patience": self.patience,
                "rul_cap": self.rul_cap,
                "device": self.device_pref,
                "random_state": self.random_state,
            },
            "best_epoch": self.best_epoch_,
            "best_val_rmse": self.best_val_rmse_,
        }
        torch.save(payload, out_path)
        self.model_.to(self.device_)
        return out_path

    @classmethod
    def load(cls, path: str | Path, device: str = "auto") -> PyTorchGRUTrainer:
        """Load a saved PyTorchGRUTrainer checkpoint."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        init_kwargs = dict(payload["init_kwargs"])
        init_kwargs["device"] = device
        trainer = cls(**init_kwargs)
        trainer.model_ = GRURULNet(
            input_dim=trainer.input_dim,
            hidden_size=trainer.hidden_size,
            num_layers=trainer.num_layers,
            dropout=trainer.dropout,
        )
        trainer.model_.load_state_dict(payload["state_dict"])
        trainer.model_.to(trainer.device_)
        trainer.best_epoch_ = int(payload.get("best_epoch", trainer.max_epochs))
        trainer.best_val_rmse_ = payload.get("best_val_rmse")
        return trainer
