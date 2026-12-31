# Investigation notebooks

Each notebook in this directory is one dated, self-contained investigation against a specific kernel commit -- a sweep over configuration, an analysis of behavior, or a comparison against a prior baseline. Notebooks are never edited in place once committed; a follow-up investigation (e.g. against a changed kernel) gets its own new `<date>-<slug>.ipynb` file so the series stays a readable history of how the simulation's behavior has evolved, without digging through git blame on a single mutated file.

## Starting a new investigation

Each notebook answers its own question and is free to structure itself however that requires -- which diagnostics to run, in what order, with what commentary. What's shared across investigations is the mechanical, non-narrative code: `sweep_utils.py` (right here in this directory, so `import sweep_utils` works directly -- Jupyter's kernel cwd is the notebook's own directory) holds it, kept separate from the simulation kernel in `src/simlab` since none of it is used by the CLI or by a single `execute_run()` call -- it exists purely to orchestrate and compare many runs for notebook analysis, sparing every investigation from reimplementing (or silently redoing slightly wrong) the same logic.

- `reproducibility_header(experiment_name)` -- call this first; it records which code the notebook ran on (see below).
- `expand_ofat_scenarios(baseline_cfg, axes)` / `run_sweep(scenarios, seeds, steps)` -- build and execute a sweep.
- `between_scenario_variance_share(df, metric)` -- scenario-vs-seed variance decomposition.
- `predictability_probe(df, feature_cols, regression_targets, binary_target)` -- grouped-CV linear/random-forest probe. Requires the `notebook` uv dependency group (`uv run --group notebook ...`).
- `plot_variance_shares` / `plot_parameter_response` / `plot_predictability` -- matching plots.

See `2026-08-08-baseline-behavior-sweep.ipynb` for a worked example, or `sweep_utils.py` for full function docs. If a new investigation needs a pattern that isn't in there yet (e.g. Latin-hypercube sampling instead of OFAT), write it in the notebook first -- only promote it into `sweep_utils.py` once a second notebook actually needs the same thing, so the module doesn't accumulate speculative generality ahead of real reuse.

## Which kernel a notebook ran on

The reproducibility header records `kernel_version`, git's hash of the contents of `src/simlab`. It identifies the kernel's files rather than a commit, so squash merges, rebases, and commits that don't touch the kernel leave it unchanged. Two notebooks with the same `kernel_version` ran on identical kernel code.

A kernel change and the notebook investigating it can share a PR. Commit the kernel change before running the notebook; otherwise the hash is marked `(uncommitted changes)` and doesn't describe the code that ran. Before merging, compare the notebook's `kernel_version` with `git rev-parse HEAD:src/simlab`. If they differ, the kernel changed after the notebook ran: rerun it, unless the change can't affect behavior (a comment, say). Nothing enforces this.

## Index

Each notebook's own reproducibility header (its first code cells) records the git branch, commit, and kernel version it was run against -- that's the authoritative version record. The table below is just an index for finding and skimming prior investigations; add a row whenever a new notebook lands.

| Date | Notebook | Kernel commit | Finding |
|---|---|---|---|
| 2026-08-08 | [baseline-behavior-sweep](2026-08-08-baseline-behavior-sweep.ipynb) | `8d8e5bf` | With any truth-grounded channel present, the kernel converges to truth-aligned consensus in 100% of 240 runs across a broad OFAT + interaction grid; social parameters (bounded confidence, dynamic trust) are mechanically active but outcome-dormant in that regime, and only produce persistent disagreement once the truth-grounded channel is removed entirely. |
