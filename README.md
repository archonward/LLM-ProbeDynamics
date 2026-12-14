# LLM-ProbeDynamics

This project investigates whether linear probes of language model hidden states can
still distinguish correct from incorrect answers as model calibration changes
during post-training. The repository currently covers M1.1, repository and
environment setup.

## CPU setup and verification

Install uv and run these commands from the repository root. uv can obtain Python
3.11 if needed, or use an existing compatible installation.

```sh
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
uv run python scripts/check_environment.py
```

The lock covers 64-bit x86 Windows and Linux and selects the official CPU
PyTorch wheels on both. The locked Linux CPU wheel requires glibc 2.28 or
newer. Initial setup can download Python and dependency
packages. The tests and diagnostics use installed packages and local fixtures.
The diagnostic command prints JSON with the selected device, CUDA and GPU
details, and dependency versions.

## Configuration

The diagnostics default to `configs/default.yaml`. Use
`uv run python scripts/check_environment.py --config path/to/settings.yaml`
for a custom configuration. Use `device: cpu` to force CPU, `device: auto`
to select CUDA when available, or `device: cuda` to require CUDA. An explicit
CUDA request produces an error if the installed PyTorch cannot access a GPU.

Relative directory paths are resolved from the YAML file's directory. Set
`data_dir`, `artifact_dir`, and `log_dir` to absolute paths in a local YAML
file to use cluster scratch storage. Local files named `*.local.yaml` are
ignored by Git. The loader does not create the directories. `model_id` is
metadata only in M1.1.

## Reproducibility

`probe_dynamics.reproducibility.set_seed(42, deterministic=True)` seeds the
global Python, NumPy and PyTorch CPU RNGs and all CUDA RNGs when CUDA is
available. Pass the configured seed explicitly. The default
`deterministic=False` disables PyTorch deterministic algorithms mode.
Seed separately any independent RNGs you construct, such as NumPy
`default_rng` instances. Identical seeds do not guarantee bitwise-identical
results across devices, PyTorch releases or hardware. Some CUDA operations
also need environment settings before execution in deterministic mode.
[PyTorch reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html)

## Linux GPU adaptation

For a future NUS SoC run, check the NVIDIA driver and GPU visibility in the
allocated compute environment. In a separate checkout or branch, select the
official CUDA-enabled PyTorch wheel index compatible with that driver. Update
the `torch` source and index in `pyproject.toml`, regenerate the lock with
`uv lock`, and run `uv sync --locked`. Record the GPU lock and then run the
diagnostics with `device: cuda` to verify GPU access. Use approved cluster
scratch paths for data, artifacts, logs and any future Hugging Face cache
(`HF_HOME`). M1.1 verifies the CPU environment on Windows.
[PyTorch installation selector](https://docs.pytorch.org/get-started/locally/)
[uv PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/)

## Research documents

- [Research context](docs/research_context.md)
- [Provisional protocol](docs/research_protocol.md)
- [Literature register](docs/literature.md)
- [Milestone roadmap](docs/roadmap.md)
- [Experiment log template](docs/experiment_log.md)
