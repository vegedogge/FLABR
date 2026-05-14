from __future__ import annotations

import argparse
import platform
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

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

from main_server import AggregationServer, federated_learning_loop as run_fl_loop


WORLD_SIZE = 3


def _require_runtime() -> None:
    if platform.system().lower().startswith("win"):
        raise RuntimeError(
            "CrypTen is typically supported on Linux/macOS multiprocessing setups, "
            "not native Windows. Run this code in a Linux environment or WSL."
        )
    if crypten is None or mpc is None or torch is None:
        raise ImportError(
            "CrypTen and PyTorch are required. Install crypten and torch before running main.py."
        )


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
    Thin orchestration wrapper around the CrypTen-backed FL loop.
    """
    return run_fl_loop(
        clean_data=clean_data,
        client_datasets=client_datasets,
        epochs=epochs,
        learning_rate=learning_rate,
        dbscan_eps=dbscan_eps,
        dbscan_min_samples=dbscan_min_samples,
        initial_model=initial_model,
        plaintext_device=plaintext_device,
        encryption_src=encryption_src,
        random_seed=random_seed,
        verbose=verbose,
    )


def generate_synthetic_fl_data(
    num_clients: int,
    grad_dim: int,
    clean_samples: int = 64,
    client_samples: int = 32,
    noise_std: float = 0.1,
    attack_fraction: float = 0.0,
    attack_scale: float = 8.0,
    random_seed: Optional[int] = None,
) -> Tuple[Tuple[np.ndarray, np.ndarray], List[Tuple[np.ndarray, np.ndarray]], Dict[str, Any]]:
    if num_clients <= 0:
        raise ValueError("num_clients must be positive.")
    if grad_dim <= 0:
        raise ValueError("grad_dim must be positive.")
    if clean_samples <= 0 or client_samples <= 0:
        raise ValueError("Sample counts must be positive.")
    if noise_std < 0:
        raise ValueError("noise_std must be non-negative.")
    if not 0.0 <= attack_fraction <= 1.0:
        raise ValueError("attack_fraction must lie in [0, 1].")

    rng = np.random.default_rng(random_seed)
    true_weights = rng.normal(size=grad_dim).astype(np.float32)

    clean_x = rng.normal(size=(clean_samples, grad_dim)).astype(np.float32)
    clean_noise = noise_std * rng.normal(size=clean_samples).astype(np.float32)
    clean_y = (clean_x @ true_weights + clean_noise).astype(np.float32)
    clean_data = (clean_x, clean_y)

    attacked_clients = max(0, min(num_clients, int(round(num_clients * attack_fraction))))
    attack_indices = set(rng.choice(num_clients, size=attacked_clients, replace=False).tolist())

    client_datasets: List[Tuple[np.ndarray, np.ndarray]] = []
    for client_id in range(num_clients):
        client_x = rng.normal(size=(client_samples, grad_dim)).astype(np.float32)
        local_weights = true_weights + 0.15 * rng.normal(size=grad_dim).astype(np.float32)
        local_noise = noise_std * rng.normal(size=client_samples).astype(np.float32)
        client_y = (client_x @ local_weights + local_noise).astype(np.float32)

        if client_id in attack_indices:
            perturbation = attack_scale * rng.normal(size=client_samples).astype(np.float32)
            client_y = (client_y + perturbation).astype(np.float32)

        client_datasets.append((client_x, client_y))

    metadata = {
        "true_weights": true_weights,
        "attack_indices": sorted(attack_indices),
        "num_attacked_clients": attacked_clients,
    }
    return clean_data, client_datasets, metadata


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CrypTen-based local simulator for 3PC FL with 1D-FEM."
    )
    parser.add_argument("--clients", type=int, default=12, help="Number of FL clients.")
    parser.add_argument("--dim", type=int, default=8, help="Gradient/model dimension.")
    parser.add_argument("--epochs", type=int, default=5, help="Number of FL rounds.")
    parser.add_argument("--clean-samples", type=int, default=96)
    parser.add_argument("--client-samples", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--dbscan-eps", type=float, default=0.9)
    parser.add_argument("--dbscan-min-samples", type=int, default=None)
    parser.add_argument("--noise-std", type=float, default=0.1)
    parser.add_argument("--attack-fraction", type=float, default=0.2)
    parser.add_argument("--attack-scale", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--plaintext-device", type=str, default="cpu")
    parser.add_argument("--encryption-src", type=int, default=0)
    parser.add_argument("--quiet", action="store_true")
    return parser


def _build_config(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "clients": args.clients,
        "dim": args.dim,
        "epochs": args.epochs,
        "clean_samples": args.clean_samples,
        "client_samples": args.client_samples,
        "learning_rate": args.learning_rate,
        "dbscan_eps": args.dbscan_eps,
        "dbscan_min_samples": args.dbscan_min_samples,
        "noise_std": args.noise_std,
        "attack_fraction": args.attack_fraction,
        "attack_scale": args.attack_scale,
        "seed": args.seed,
        "plaintext_device": args.plaintext_device,
        "encryption_src": args.encryption_src,
        "verbose": not args.quiet,
    }


if mpc is not None:

    @mpc.run_multiprocess(world_size=WORLD_SIZE)
    def _launch_crypten_job(config: Dict[str, Any]):
        clean_data, client_datasets, metadata = generate_synthetic_fl_data(
            num_clients=config["clients"],
            grad_dim=config["dim"],
            clean_samples=config["clean_samples"],
            client_samples=config["client_samples"],
            noise_std=config["noise_std"],
            attack_fraction=config["attack_fraction"],
            attack_scale=config["attack_scale"],
            random_seed=config["seed"],
        )

        server = federated_learning_loop(
            clean_data=clean_data,
            client_datasets=client_datasets,
            epochs=config["epochs"],
            learning_rate=config["learning_rate"],
            dbscan_eps=config["dbscan_eps"],
            dbscan_min_samples=config["dbscan_min_samples"],
            plaintext_device=config["plaintext_device"],
            encryption_src=config["encryption_src"],
            random_seed=config["seed"],
            verbose=config["verbose"],
        )

        rank = crypten.communicator.get().get_rank()
        if rank == 0:
            print("Training completed.")
            print(f"Final global model shape: {tuple(server.global_model.shape)}")
            print(f"Synthetic attacked clients: {metadata['attack_indices']}")
            if server.training_history:
                last_round = server.training_history[-1]
                print(
                    "Last round honest clients: "
                    f"{last_round['num_honest']}/{len(client_datasets)}"
                )
        return server.global_model

else:

    def _launch_crypten_job(config: Dict[str, Any]):
        raise ImportError("CrypTen is not installed, so the multiprocess launcher is unavailable.")


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    _require_runtime()
    config = _build_config(args)
    return _launch_crypten_job(config)


if __name__ == "__main__":
    main()
