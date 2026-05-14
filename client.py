from __future__ import annotations

from typing import Any, Tuple

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - depends on local environment
    torch = None


def _require_torch() -> None:
    if torch is None:
        raise ImportError(
            "PyTorch is required for the CrypTen-based implementation. "
            "Install torch before running this module."
        )


class Client:
    """
    Plaintext FL client.

    This class is intentionally limited to local training and plaintext tensor
    preparation. Secret sharing and encrypted tensor creation are delegated to
    CrypTen in the MPC layer.
    """

    def __init__(self, client_id: int, local_data: Any, device: str = "cpu"):
        self.id = client_id
        self.data = local_data
        self.device = device

    def local_training(self, global_model_weights) -> "torch.Tensor":
        """
        Compute a full-batch local gradient of shape (d,) in plaintext.

        Args:
            global_model_weights: Plain global model weights of shape (d,).

        Returns:
            Plain torch.float32 gradient tensor on CPU.
        """
        _require_torch()
        features, labels = self._parse_local_data(self.data)
        weights = self._coerce_weights(global_model_weights)

        if features.shape[1] != weights.numel():
            raise ValueError(
                f"Feature dimension {features.shape[1]} does not match weight "
                f"dimension {weights.numel()}."
            )

        model = torch.nn.Linear(weights.numel(), 1, bias=False).to(self.device)
        with torch.no_grad():
            model.weight.copy_(weights.view(1, -1).to(self.device))

        x_tensor = features.to(self.device)
        y_tensor = labels.view(-1, 1).to(self.device)

        model.zero_grad(set_to_none=True)
        predictions = model(x_tensor)
        loss = torch.nn.functional.mse_loss(predictions, y_tensor)
        loss.backward()

        gradient = model.weight.grad.detach().reshape(-1).to("cpu", dtype=torch.float32)
        return gradient

    def export_plain_gradient(self, gradient) -> "torch.Tensor":
        """
        Normalize a gradient into a CPU float32 tensor before MPC placement.
        """
        _require_torch()
        if isinstance(gradient, np.ndarray):
            gradient = torch.from_numpy(gradient)
        if not torch.is_tensor(gradient):
            raise TypeError("gradient must be a numpy array or torch tensor.")
        return gradient.detach().clone().to(device="cpu", dtype=torch.float32).reshape(-1)

    @staticmethod
    def _parse_local_data(local_data: Any) -> Tuple["torch.Tensor", "torch.Tensor"]:
        _require_torch()
        if isinstance(local_data, dict):
            if "x" in local_data and "y" in local_data:
                features = local_data["x"]
                labels = local_data["y"]
            elif "features" in local_data and "labels" in local_data:
                features = local_data["features"]
                labels = local_data["labels"]
            else:
                raise ValueError(
                    "local_data dict must contain ('x', 'y') or "
                    "('features', 'labels')."
                )
        elif isinstance(local_data, (tuple, list)) and len(local_data) == 2:
            features, labels = local_data
        else:
            raise TypeError(
                "local_data must be a (features, labels) pair or a matching dict."
            )

        features = torch.as_tensor(features, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.float32).reshape(-1)

        if features.ndim != 2:
            raise ValueError("features must have shape (num_samples, d).")
        if labels.ndim != 1:
            raise ValueError("labels must have shape (num_samples,).")
        if features.shape[0] != labels.shape[0]:
            raise ValueError("features and labels must contain the same number of samples.")
        return features, labels

    @staticmethod
    def _coerce_weights(global_model_weights) -> "torch.Tensor":
        _require_torch()
        if isinstance(global_model_weights, np.ndarray):
            global_model_weights = torch.from_numpy(global_model_weights)
        weights = torch.as_tensor(global_model_weights, dtype=torch.float32).reshape(-1)
        return weights.to("cpu")
