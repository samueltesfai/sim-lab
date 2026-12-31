# Simulation Lab: Belief Dynamics on Social Networks

<p align="center">
  <img src="docs/assets/demo.gif" alt="Simulation demo">
</p>

An agent-based simulation of how beliefs spread and update on a directed social network. Agents form beliefs from three distinct information channels — passive observation, active verification, and secondhand hearing from neighbors — and weigh new evidence against how much they trust its source. Each run is config-driven, deterministic, and fingerprinted, so the same scenario always reproduces the same result and different scenarios are never mistaken for the same one.

See [`docs/model.md`](docs/model.md) for the full belief-update model and [`docs/config.md`](docs/config.md) for the YAML config reference.

---

## Investigations

SimLab uses reproducible computational experiments to investigate how
individual decision rules, information availability, and network
interactions influence collective belief dynamics.

### [Baseline Behavior Sweep](notebooks/2026-08-08-baseline-behavior-sweep.ipynb)

An exploratory investigation spanning 26 simulation configurations,
260 runs, and 78,000 simulation steps.

The investigation examines behavioral diversity, parameter sensitivity,
stochastic variability, and outcome predictability through variance
decomposition and machine learning with grouped cross-validation.

Key findings:

- Access to independent evidence dominated final belief accuracy across
  the tested configurations.
- When agents had independent evidence, social mechanisms influenced
  communication, trust, and convergence dynamics but had little effect
  on final accuracy.
- Removing independent evidence produced persistent disagreement.
- Under the tested scoring rules, broadcasting was never selected because
  individual communication consistently outscored it whenever neighbors
  were available.
- Linear and random forest models struggled to generalize to unseen
  configurations across most prediction targets. Limited configuration
  coverage remains a possible explanation.

See the [investigation index](notebooks/README.md) for the notebook
series and reproducibility workflow.

## Getting Started

```bash
pip install -e .
```

This installs `simlab-viz` and `simlab-run` (equivalently `python -m simlab.viz_cli` / `python -m simlab.runner`). Pass `-h` to either for the full list of flags.

### Visualization

Live matplotlib view of the network as it runs:

```bash
simlab-viz --config configs/default.yaml --steps 500
```

### Headless runs

No visualization; writes a self-contained, reproducible run artifact (`manifest.json`, `summary.json`, `trajectory.csv`) to `<output-dir>/<run-id>/`:

```bash
simlab-run --config configs/default.yaml --steps 500
```

## Development

Development uses [uv](https://docs.astral.sh/uv/). The pre-commit hooks need it too.

```bash
uv sync                       # install the project and dev tools
uv run pre-commit install     # once per clone: run checks on every commit
uv run pytest                 # run the tests
```

To work on the [investigation notebooks](notebooks/README.md), also install their dependencies:

```bash
uv sync --group notebook
```
