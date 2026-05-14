from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.cluster import DBSCAN

try:
    import torch
except ImportError:  # pragma: no cover - depends on local environment
    torch = None

from client import Client
from mpc_nodes import MPCSimulator


def _require_torch() -> None:
    if torch is None:
        raise ImportError(
            "PyTorch is required for the CrypTen-based implementation. "
            "Install torch before running this module."
        )


class AggregationServer:
    """
    Central plaintext server for the CrypTen-backed FL pipeline.

    The server owns:
    - the global model in plaintext
    - the trusted clean dataset used to train the dynamic 1D-FEM projection
    - DBSCAN-based anomaly detection over decrypted 1D FEM features
    """

    def __init__(
        self,
        clean_data: Any,
        learning_rate: float = 0.01,
        dbscan_eps: float = 0.9,
        dbscan_min_samples: Optional[int] = None,
        initial_model=None,
        plaintext_device: str = "cpu",
    ):
        _require_torch()
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if dbscan_eps <= 0:
            raise ValueError("dbscan_eps must be positive.")

        self.clean_x, self.clean_y = self._parse_supervised_data(clean_data)
        self.d = self.clean_x.shape[1]
        self.learning_rate = float(learning_rate)
        self.dbscan_eps = float(dbscan_eps)
        self.dbscan_min_samples = dbscan_min_samples
        self.plaintext_device = plaintext_device

        if initial_model is None:
            self.global_model = torch.zeros(self.d, dtype=torch.float32)
        else:
            model = torch.as_tensor(initial_model, dtype=torch.float32).reshape(-1)
            if tuple(model.shape) != (self.d,):
                raise ValueError(
                    f"initial_model must have shape ({self.d},); got {tuple(model.shape)}."
                )
            self.global_model = model.detach().clone().to("cpu")

        self.last_fem_weights = None
        self.last_fem_features = None
        self.last_dbscan_labels = None
        self.last_honest_indices = None
        self.last_aggregated_gradient = None
        self.protocol_log: List[Dict[str, Any]] = []
        self.training_history: List[Dict[str, Any]] = []

    def train_dynamic_FEM(self) -> "torch.Tensor":
        """
        Train a dynamic 1D projection using trusted clean per-sample gradients.
        """
        sample_gradients = self._compute_per_sample_gradients(
            self.clean_x, self.clean_y, self.global_model
        )
        mean_gradient = sample_gradients.mean(dim=0)
        centered_gradients = sample_gradients - mean_gradient

        if centered_gradients.shape[0] >= 2 and float(torch.linalg.norm(centered_gradients)) > 0.0:
            _, _, vh = torch.linalg.svd(centered_gradients, full_matrices=False)
            direction = vh[0]
        else:
            direction = mean_gradient

        direction = direction.to(dtype=torch.float32)
        direction_norm = torch.linalg.norm(direction)
        if float(direction_norm) == 0.0:
            direction = torch.ones(self.d, dtype=torch.float32)
            direction_norm = torch.linalg.norm(direction)

        direction = direction / direction_norm
        if float(torch.dot(direction, mean_gradient.to(dtype=torch.float32))) < 0.0:
            direction = -direction

        self.last_fem_weights = direction.view(self.d, 1).detach().clone().to("cpu")
        return self.last_fem_weights

    def detect_anomalies_DBSCAN(self, encrypted_features) -> List[int]:
        """
        Decrypt 1D FEM features and run DBSCAN in plaintext.
        """
        feature_values = (
            encrypted_features.get_plain_text().detach().cpu().reshape(-1).numpy().astype(np.float32)
        )
        scaled_features = self._robust_scale_1d(feature_values).reshape(-1, 1)
        min_samples = self._resolve_dbscan_min_samples(len(feature_values))
        labels = DBSCAN(eps=self.dbscan_eps, min_samples=min_samples).fit_predict(
            scaled_features
        )

        honest_indices = np.flatnonzero(labels != -1)
        if honest_indices.size == 0:
            fallback = np.flatnonzero(np.abs(scaled_features.reshape(-1)) <= 2.5)
            honest_indices = fallback if fallback.size > 0 else np.arange(len(feature_values))

        self.last_fem_features = feature_values.copy()
        self.last_dbscan_labels = labels.copy()
        self.last_honest_indices = honest_indices.copy()
        return honest_indices.astype(int).tolist()

    def reconstruct_and_update(self, encrypted_aggregate, num_honest: int) -> "torch.Tensor":
        """
        Decrypt the aggregated encrypted gradient and update the plaintext model.
        """
        if num_honest <= 0:
            raise ValueError("num_honest must be positive.")

        aggregated_gradient = (
            encrypted_aggregate.get_plain_text().detach().cpu().reshape(-1).to(dtype=torch.float32)
        )
        mean_gradient = aggregated_gradient / float(num_honest)
        self.global_model = (self.global_model - self.learning_rate * mean_gradient).detach().clone()
        self.last_aggregated_gradient = mean_gradient.detach().clone()
        return self.global_model

    @staticmethod
    def _parse_supervised_data(data: Any) -> Tuple["torch.Tensor", "torch.Tensor"]:
        _require_torch()
        if isinstance(data, dict):
            if "x" in data and "y" in data:
                features = data["x"]
                labels = data["y"]
            elif "features" in data and "labels" in data:
                features = data["features"]
                labels = data["labels"]
            else:
                raise ValueError(
                    "clean_data dict must contain ('x', 'y') or ('features', 'labels')."
                )
        elif isinstance(data, (tuple, list)) and len(data) == 2:
            features, labels = data
        else:
            raise TypeError(
                "clean_data must be a (features, labels) pair or a matching dict."
            )

        features = torch.as_tensor(features, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.float32).reshape(-1)
        if features.ndim != 2:
            raise ValueError("Features must have shape (num_samples, d).")
        if labels.shape[0] != features.shape[0]:
            raise ValueError("Features and labels must contain the same number of samples.")
        return features.to("cpu"), labels.to("cpu")

    @staticmethod
    def _compute_per_sample_gradients(
        features: "torch.Tensor", labels: "torch.Tensor", weights: "torch.Tensor"
    ) -> "torch.Tensor":
        predictions = features @ weights.reshape(-1)
        residuals = predictions - labels
        return (2.0 * residuals.unsqueeze(1) * features).to(dtype=torch.float32)

    @staticmethod
    def _robust_scale_1d(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        median = np.median(values)
        deviations = np.abs(values - median)
        mad = np.median(deviations)
        if mad > 0:
            return (values - median) / (1.4826 * mad)

        std = float(np.std(values))
        if std > 0:
            return (values - float(np.mean(values))) / std
        return np.zeros_like(values, dtype=np.float32)

    def _resolve_dbscan_min_samples(self, num_points: int) -> int:
        if self.dbscan_min_samples is not None:
            return max(1, min(int(self.dbscan_min_samples), num_points))
        return max(2, int(np.sqrt(num_points)))


def federated_learning_loop(
    clean_data: Any,
    client_datasets: Sequence[Any],
    epochs: int,
    learning_rate: float = 0.01,
    dbscan_eps: float = 0.9,
    dbscan_min_samples: Optional[int] = None,
    initial_model=None,
    plaintext_device: str = "cpu",
    encryption_src: Optional[int] = 0,
    random_seed: Optional[int] = None,
    verbose: bool = True,
) -> AggregationServer:
    """
    Run the CrypTen-based 3PC FL loop end-to-end.
    """
    _require_torch()
    if epochs <= 0:
        raise ValueError("epochs must be positive.")
    if not client_datasets:
        raise ValueError("client_datasets must not be empty.")

    server = AggregationServer(
        clean_data=clean_data,
        learning_rate=learning_rate,
        dbscan_eps=dbscan_eps,
        dbscan_min_samples=dbscan_min_samples,
        initial_model=initial_model,
        plaintext_device=plaintext_device,
    )
    mpc = MPCSimulator(
        num_clients=len(client_datasets),
        grad_dim=server.d,
        plaintext_device=plaintext_device,
        encryption_src=encryption_src,
        random_seed=random_seed,
    )
    clients = [Client(i, data, device=plaintext_device) for i, data in enumerate(client_datasets)]

    for epoch in range(epochs):
        epoch_log: Dict[str, Any] = {
            "epoch": epoch,
            "stages": [
                "1. Broadcast plaintext global model to all clients.",
                "2. Train dynamic 1D-FEM on trusted clean data.",
                "3. Compute plaintext local client gradients.",
                "4. Place batched gradients onto the CrypTen MPC device and execute the 2-round shuffle.",
                "5. Evaluate encrypted 1D-FEM features f(X) = (XW)^2.",
                "6. Decrypt 1D features on the main server and run DBSCAN.",
                "7. Securely aggregate encrypted gradients from honest clients.",
                "8. Decrypt the aggregated gradient and update the global model.",
            ],
        }
        current_model = server.global_model.detach().clone()
        fem_weights = server.train_dynamic_FEM()
        epoch_log["model_norm_before"] = float(torch.linalg.norm(current_model))
        epoch_log["fem_weight_norm"] = float(torch.linalg.norm(fem_weights))

        plain_gradients = []
        for client in clients:
            gradient = client.local_training(current_model)
            plain_gradients.append(client.export_plain_gradient(gradient))
        gradient_matrix = torch.stack(plain_gradients, dim=0)
        epoch_log["gradient_mean_l2"] = float(torch.linalg.norm(gradient_matrix, dim=1).mean())

        shuffled_gradients = mpc.execute_2round_shuffle(plain_gradients)
        fem_features = mpc.evaluate_1D_FEM(fem_weights, shuffled_gradients)
        honest_indices = server.detect_anomalies_DBSCAN(fem_features)
        encrypted_aggregate = mpc.secure_aggregation(honest_indices, shuffled_gradients)
        updated_model = server.reconstruct_and_update(
            encrypted_aggregate, len(honest_indices)
        )
        epoch_log["shuffle_trace"] = mpc.summarize_shuffle_trace()
        epoch_log["num_honest"] = len(honest_indices)
        epoch_log["num_flagged"] = len(client_datasets) - len(honest_indices)
        epoch_log["honest_ratio"] = len(honest_indices) / float(len(client_datasets))
        epoch_log["detected_label_histogram"] = _label_histogram(server.last_dbscan_labels)
        epoch_log["fem_feature_mean"] = float(np.mean(server.last_fem_features))
        epoch_log["fem_feature_std"] = float(np.std(server.last_fem_features))
        epoch_log["update_norm"] = float(torch.linalg.norm(server.last_aggregated_gradient))
        epoch_log["model_norm_after"] = float(torch.linalg.norm(updated_model))

        server.training_history.append(
            {
                "epoch": epoch,
                "honest_indices": honest_indices,
                "num_honest": len(honest_indices),
                "fem_weights": fem_weights.detach().clone(),
                "global_model": updated_model.detach().clone(),
                "epoch_log": epoch_log,
            }
        )
        server.protocol_log.append(epoch_log)

        if verbose:
            _print_epoch_report(epoch_log, total_clients=len(client_datasets))

    return server


def _label_histogram(labels: Optional[np.ndarray]) -> Dict[str, int]:
    if labels is None:
        return {}
    unique, counts = np.unique(labels, return_counts=True)
    return {str(int(label)): int(count) for label, count in zip(unique, counts)}


def _print_epoch_report(epoch_log: Dict[str, Any], total_clients: int) -> None:
    print(f"Epoch {epoch_log['epoch']} protocol summary")
    print(
        f"  honest={epoch_log['num_honest']}/{total_clients}, "
        f"flagged={epoch_log['num_flagged']}, ratio={epoch_log['honest_ratio']:.3f}"
    )
    print(
        f"  model_norm: {epoch_log['model_norm_before']:.6f} -> "
        f"{epoch_log['model_norm_after']:.6f}, update_norm={epoch_log['update_norm']:.6f}"
    )
    print(
        f"  fem_feature_mean={epoch_log['fem_feature_mean']:.6f}, "
        f"fem_feature_std={epoch_log['fem_feature_std']:.6f}, "
        f"dbscan_labels={epoch_log['detected_label_histogram']}"
    )
    for line in epoch_log["shuffle_trace"]:
        print(f"  shuffle: {line}")
