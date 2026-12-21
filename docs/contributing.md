# Contributing and documentation policy

Docs change in the same commit as the code:

| change | page |
|---|---|
| new, removed or renamed metric column | `docs/metrics.md` |
| detection kind, threshold, scoring rule | `docs/detection.md`, the report's hover text (`report.how_texts`), and the how-it-works page (`how_it_works.html`: its numbers fill in from the code, its words do not) |
| attribution scope, usual-causes text or cause-check rule | `docs/detection.md` |
| CLI command or option | `docs/reference/cli.md` |
| input format, data link, link format, config file setting | `docs/data.md` |
| served error volume, overlay layer or its display range (`qc.py`, `serve.py`) | `docs/data.md` (Live error overlays) |
| report or index page layout, on-screen wording (`attribution.KIND_NAME`, `TIER_LABEL`, `evidence.VERDICT_LABEL`) or problem grouping | `docs/getting-started.md`, `docs/detection.md` (Problems), `docs/reference/cli.md` (index) |
| new results on reference datasets | `docs/validation.md` |
| shipped roadmap item | remove from `docs/roadmap.md`, document where it landed |
| module, cache, where a threshold lives, how to run or rebuild | `docs/developer.md` |

`tests/test_docs.py` fails if a metric column, detection kind or CLI command is
undocumented. `mkdocs build --strict` catches broken links.

```bash
uv sync --extra serve --group dev --group docs
uv run pytest -q && uv run ruff check src tests && uv run mkdocs build --strict
```

`tests/test_realdata.py` checks detection on the two reference acquisitions
([Validation](validation.md)): the Mouse-A stripe is one sample-wide, one-sided
problem, and neither dataset has any sideways shift or brightness jump flagged. Their metrics are too
large to commit. It reads them where `analyze` puts them under your output
root (`root` in the [config file](data.md#local-configuration), or
`$LICONN_ERR_ROOT`), else from `results/mouse_a` and `results/mouse_b`, and skips
without them, as in CI. It also reads each dataset's `dataset.xml`, so it
needs read access to the acquisitions. Run `liconn-err analyze` on both once
before changing detection.

Give every detection change a causal form, one that judges a slice from the
slices before it, so detection can run during acquisition
([For developers](developer.md#conventions)).

Work on a feature branch and open a PR into `main`.

The `serve` extra installs [chunkmirage](https://github.com/JaneliaSciComp/chunkmirage)
from PyPI at the version pinned in `uv.lock`; update it with
`uv lock --upgrade-package chunkmirage`. CI syncs with `UV_FROZEN=1`.
