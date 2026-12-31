# Investigation notebooks

Each notebook here is one dated, self-contained investigation of the simulation kernel. Notebooks are never edited in place once merged to `main`: a follow-up gets its own `<date>-<slug>.ipynb`, so the series stays a readable history of how the kernel's behavior has evolved. The exception is a small fix that doesn't change results or conclusions, such as a broken link.

## Starting a new investigation

Structure each notebook however its question requires. The only shared convention is to call `reproducibility_header()` from `sweep_utils.py` first, so the notebook records which code it ran on.

`sweep_utils.py` also holds helpers from earlier investigations. Use whichever fit; none are required, and they may not suit every question. Write new analysis code in the notebook first, and move it into `sweep_utils.py` only once a second notebook needs it.

Notebooks need the `notebook` dependency group:

```bash
uv sync --group notebook
```

## Which kernel a notebook ran on

The header records `kernel_version`, git's hash of the contents of `src/simlab`. It identifies the kernel's files rather than a commit, so squash merges, rebases, and commits that don't touch the kernel leave it unchanged.

A kernel change and the notebook investigating it can share a PR:

1. Commit the kernel change before running the notebook. Otherwise the hash is marked `(uncommitted changes)` and doesn't describe the code that ran.
2. Before merging, compare the notebook's `kernel_version` with `git rev-parse HEAD:src/simlab`. If they differ, rerun the notebook, unless the change can't affect behavior (a comment, say).

## Index

Add a row for each new notebook.

| Date | Notebook | Kernel version | Finding |
|---|---|---|---|
| 2026-08-08 | [baseline-behavior-sweep](2026-08-08-baseline-behavior-sweep.ipynb) | `7ee1cdc` | Access to the truth shaped outcomes far more than social influence did. When agents could observe and verify, every run ended close to the truth; social settings changed how agents got there (communication, trust, convergence time) but barely how accurate they ended up. When they could do neither, disagreement persisted in every run. The action-scoring rules also limit social influence: `BROADCAST` can never be chosen, and `COMMUNICATE` favors the neighbors most likely to reject a message when confidence bounds are narrow. Partial or unequal access to the truth is untested. |
