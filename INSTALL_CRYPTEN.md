# CrypTen Setup

This project targets a CrypTen-backed 3PC simulation and should be run on Linux or WSL. Native Windows execution is not supported by CrypTen.

## Recommended environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

## Install dependencies

If you need a specific PyTorch build for your CPU / CUDA stack, install PyTorch first from the official selector and then install the remaining project dependencies:

```bash
pip install -r requirements.txt
```

## Smoke test

```bash
python -m py_compile client.py mpc_nodes.py main_server.py main.py
python main.py --clients 6 --dim 4 --epochs 2 --clean-samples 24 --client-samples 12
```

## Notes

- CrypTen's official docs state Linux and Mac are supported and Windows is not.
- This project launches a local 3-party job via `@mpc.run_multiprocess(world_size=3)`.
- For GPU runs, use a PyTorch build compatible with your CUDA environment before installing CrypTen.
