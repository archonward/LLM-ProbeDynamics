# LLM-ProbeDynamics

This project investigates whether linear probes of language model hidden states can
still distinguish correct from incorrect answers as model calibration changes
during post-training. M1.2 adds pinned SmolLM2 CPU inference and an exploratory
model suitability pilot.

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
ignored by Git. The loader does not create the directories. The default model
configuration uses `HuggingFaceTB/SmolLM2-135M-Instruct`, a single immutable
`model_revision` for both model and tokenizer, `model_dtype: float32` and
`max_new_tokens: 32`. Set `model_cache_dir` to move the weights cache, or
set `local_files_only: true` to use existing model and pilot data files.

## M1.2 experiments

Run these commands separately from the unit tests. On the first run, the smoke
test downloads the pinned model and tokenizer. The pilot downloads ARC-Easy
validation and the PIQA authors' validation questions and labels. The default
paths for weights, data and JSON reports are ignored by Git.

```sh
uv run --locked python scripts/smoke_test_model.py
uv run --locked python scripts/smoke_test_model.py --local-files-only --output artifacts/m1.2-smoke-offline.json
uv run --locked python scripts/evaluate_suitability.py
```

Both scripts accept `--config`, `--output`, `--local-files-only` and
`--cpu-threads` (default 4). The default output files are
`artifacts/m1.2-smoke.json` and `artifacts/m1.2-suitability.json`. The pilot
reports confidence conditional on the displayed choices. See the
[protocol](docs/research_protocol.md) for scoring and dataset provenance and the
[experiment log](docs/experiment_log.md) for results.

## M1.2A evaluation bias diagnostics

With the M1.2 cache and pilot JSON available, run the order and scoring
diagnostics, then the published recipe on the same validation subset.

```sh
uv run --locked --offline python scripts/investigate_evaluation_bias.py
uv run --locked --offline python scripts/investigate_evaluation_bias.py --published-only
```

The diagnostic script uses only cached model and data files. It reads the
original M1.2 report and writes separate JSON reports to `artifacts/`.
Use `--output` with a new path for a repeat run. The protocol, results and
upstream source links are in the [M1.2A research note](docs/m1.2a-evaluation-bias.md).

## M1.3 held-out evaluation and activation smoke test

Run from the repository root with the pinned M1.2 model and validation
datasets in the local cache.

```sh
uv sync --locked
uv run --locked --offline python scripts/evaluate_held_out.py
uv run --locked --offline python scripts/smoke_test_activations.py
uv run --locked --offline ruff check .
uv run --locked --offline ruff format --check .
uv run --locked --offline pytest -q
```

The suitability script reads the committed held-out manifest and saves
`artifacts/m1.3-held-out.json`. Use `--output` for a fresh report path. The
activation script requires a passing report, accepts a custom path via
`--held-out` and saves the JSON and
compressed NPZ bundle in `artifacts/m1.3-activations/`. Use `--output-dir`
for a fresh bundle, `--layers` followed by one-based block depths to choose
specific layers, or `--all-layers` for the 30 block depths.

The NPZ uses a Unicode `sample_ids` array and two float32 arrays,
`question_only` and `selected_answer`. Both arrays use
`[question, block depth, hidden dimension]` order and match the JSON rows
by sample ID. JSON records zero-based token positions and token IDs for
both representations. See the [research protocol](docs/research_protocol.md)
and [experiment log](docs/experiment_log.md).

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
- [Experiment log and template](docs/experiment_log.md)
