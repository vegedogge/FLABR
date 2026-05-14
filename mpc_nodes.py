from __future__ import annotations

from typing import List, Optional, Sequence

try:
    import crypten
    import crypten.mpc as mpc
except ImportError:  # pragma: no cover - depends on local environment
    crypten = None
    mpc = None

try:
    import torch
except ImportError:  # pragma: no cover - depends on local environment
    torch = None


def _require_crypten_runtime() -> None:
    if crypten is None or mpc is None or torch is None:
        raise ImportError(
            "CrypTen and PyTorch are required for the MPC implementation. "
            "Install crypten and torch before running this module."
        )


class MPCSimulator:
    """
    CrypTen-backed 3PC orchestration layer.

    This simulator no longer implements raw secret sharing or ring arithmetic in
    Python. Instead, it relies on CrypTen encrypted tensors and keeps the Python
    layer focused on:
    - plaintext-to-MPC placement
    - public permutation logic for the 2-round shuffle
    - encrypted tensor math for 1D-FEM and secure aggregation
    """

    def __init__(
        self,
        num_clients: int,
        grad_dim: int,
        plaintext_device: str = "cpu",
        encryption_src: Optional[int] = 0,
        random_seed: Optional[int] = None,
    ):
        _require_crypten_runtime()
        if num_clients <= 0:
            raise ValueError("num_clients must be positive.")
        if grad_dim <= 0:
            raise ValueError("grad_dim must be positive.")

        self.N = num_clients
        self.d = grad_dim
        self.plaintext_device = plaintext_device
        self.encryption_src = encryption_src

        self._generator = torch.Generator(device="cpu")
        if random_seed is not None:
            self._generator.manual_seed(int(random_seed))

        self.pi_12 = None
        self.pi_23 = None
        self.pi_31 = None

        self.last_plain_gradients = None
        self.last_shuffled_gradients = None
        self.last_fem_features = None
        self.last_shuffle_trace = []

        self.setup_preprocessing_randomness()

    def setup_preprocessing_randomness(self):
        """
        Generate public preprocessing randomness for local prototyping.

        In this CrypTen-based version, low-level ABY3 / RSS preprocessing is
        delegated to the MPC backend. The Python layer keeps only the public row
        permutations used by the high-level shuffle logic.
        """
        self.pi_12 = torch.randperm(self.N, generator=self._generator)
        self.pi_23 = torch.randperm(self.N, generator=self._generator)
        self.pi_31 = torch.randperm(self.N, generator=self._generator)

    def place_plaintext_gradients(self, gradients: Sequence["torch.Tensor"]) -> "torch.Tensor":
        """
        Move per-client plaintext gradients onto the plaintext device as a batch.
        """
        _require_crypten_runtime()
        if len(gradients) != self.N:
            raise ValueError(f"Expected {self.N} client gradients, received {len(gradients)}.")

        batch: List[torch.Tensor] = []
        for idx, gradient in enumerate(gradients):
            tensor = torch.as_tensor(gradient, dtype=torch.float32).reshape(-1).to("cpu")
            if tensor.shape != (self.d,):
                raise ValueError(
                    f"Gradient at index {idx} must have shape ({self.d},); got {tuple(tensor.shape)}."
                )
            batch.append(tensor)

        stacked = torch.stack(batch, dim=0).to(self.plaintext_device)
        self.last_plain_gradients = stacked.detach().clone().to("cpu")
        return stacked

    def move_plaintext_to_mpc(self, plaintext_tensor: "torch.Tensor"):
        """
        Encrypt a plaintext tensor onto CrypTen's arithmetic MPC device.
        """
        _require_crypten_runtime()
        kwargs = {"ptype": crypten.mpc.arithmetic}
        if self.encryption_src is not None:
            try:
                return crypten.cryptensor(plaintext_tensor, src=self.encryption_src, **kwargs)
            except TypeError:
                pass
        return crypten.cryptensor(plaintext_tensor, **kwargs)

    def execute_2round_shuffle(self, gradients: Sequence["torch.Tensor"]):
        """
        Encrypt batched client gradients and apply the 2-round logical shuffle.

        The C++ backend handles replicated sharing internally. At the Python
        level we model the shuffle as three public row permutations applied to an
        encrypted batch tensor.
        """
        plaintext_batch = self.place_plaintext_gradients(gradients)
        encrypted_batch = self.move_plaintext_to_mpc(plaintext_batch)
        self.last_shuffle_trace = [
            {
                "stage": "placement",
                "detail": "Stack plaintext client gradients on the plaintext device.",
                "shape": tuple(plaintext_batch.shape),
                "device": str(plaintext_batch.device),
            },
            {
                "stage": "encryption",
                "detail": "Move the batched gradient tensor from the plaintext device to the CrypTen MPC device.",
                "shape": tuple(plaintext_batch.shape),
                "src": self.encryption_src,
            },
        ]

        round1_local = self._permute_rows(encrypted_batch, self.pi_12, width=self.d)
        self.last_shuffle_trace.append(
            {
                "stage": "round1.pi_12",
                "detail": "Round 1 local permutation under public permutation pi_12.",
                "permutation_head": self.pi_12[: min(8, self.N)].tolist(),
            }
        )
        round1_exchange = self._permute_rows(round1_local, self.pi_31, width=self.d)
        self.last_shuffle_trace.append(
            {
                "stage": "round1.pi_31",
                "detail": "Round 1 exchange permutation under public permutation pi_31.",
                "permutation_head": self.pi_31[: min(8, self.N)].tolist(),
            }
        )
        shuffled_batch = self._permute_rows(round1_exchange, self.pi_23, width=self.d)
        self.last_shuffle_trace.append(
            {
                "stage": "round2.pi_23",
                "detail": "Round 2 final permutation under public permutation pi_23.",
                "permutation_head": self.pi_23[: min(8, self.N)].tolist(),
            }
        )

        self.last_shuffled_gradients = shuffled_batch
        return shuffled_batch

    def evaluate_1D_FEM(self, W_plain, shuffled_gradients=None):
        """
        Evaluate the shallow FEM feature f(X) = (XW)^2 on encrypted gradients.

        Args:
            W_plain: Plain projection vector of shape (d,) or (d, 1).
            shuffled_gradients: Optional encrypted gradient batch of shape (N, d).

        Returns:
            Encrypted 1D FEM features of shape (N, 1).
        """
        _require_crypten_runtime()
        encrypted_batch = (
            self.last_shuffled_gradients if shuffled_gradients is None else shuffled_gradients
        )
        if encrypted_batch is None:
            raise RuntimeError("execute_2round_shuffle must be called before evaluate_1D_FEM.")

        weight = torch.as_tensor(W_plain, dtype=torch.float32).reshape(self.d, 1).to(
            self.plaintext_device
        )
        projected = (encrypted_batch * weight.view(1, self.d)).sum(dim=1, keepdim=True)
        features = projected.square()
        self.last_fem_features = features
        return features

    def secure_aggregation(self, honest_indices: Sequence[int], shuffled_gradients=None):
        """
        Aggregate the encrypted gradients corresponding to honest clients.
        """
        _require_crypten_runtime()
        encrypted_batch = (
            self.last_shuffled_gradients if shuffled_gradients is None else shuffled_gradients
        )
        if encrypted_batch is None:
            raise RuntimeError("execute_2round_shuffle must be called before secure_aggregation.")

        index_tensor = self._normalize_indices(honest_indices)
        gather_index = index_tensor.view(-1, 1).repeat(1, self.d)
        selected = encrypted_batch.gather(dim=0, index=gather_index)
        return selected.sum(dim=0)

    def summarize_shuffle_trace(self) -> List[str]:
        """
        Return a human-readable trace of the last encrypted shuffle execution.
        """
        if not self.last_shuffle_trace:
            return []

        lines = []
        for item in self.last_shuffle_trace:
            line = f"{item['stage']}: {item['detail']}"
            if "shape" in item:
                line += f" shape={item['shape']}"
            if "device" in item:
                line += f" device={item['device']}"
            if "src" in item:
                line += f" src={item['src']}"
            if "permutation_head" in item:
                line += f" head={item['permutation_head']}"
            lines.append(line)
        return lines

    def _permute_rows(self, encrypted_tensor, permutation: "torch.Tensor", width: int):
        gather_index = permutation.view(-1, 1).repeat(1, width).to("cpu")
        return encrypted_tensor.gather(dim=0, index=gather_index)

    def _normalize_indices(self, honest_indices: Sequence[int]) -> "torch.Tensor":
        index_tensor = torch.as_tensor(list(honest_indices), dtype=torch.long).reshape(-1)
        if index_tensor.numel() == 0:
            raise ValueError("honest_indices must not be empty.")
        if torch.any(index_tensor < 0) or torch.any(index_tensor >= self.N):
            raise IndexError("honest_indices contains an out-of-range client index.")
        return index_tensor.to("cpu")
