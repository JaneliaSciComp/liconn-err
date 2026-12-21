# liconn-err: notes for AI-assisted sessions

Find problem slices (blur, jitter, z-step, intensity, frame problems; not all are acquisition errors) in LICONN
expansion light-microscopy tile stacks from BigStitcher datasets, attribute each to a
likely source (tile-local / regional / sample-wide), and report with Neuroglancer links.
LICONN is light microscopy, not EM.

## Workflow

- Env: `uv sync --extra serve --group dev --group docs` (the `serve` extra is chunkmirage from PyPI,
  pinned in uv.lock; `uv lock --upgrade-package chunkmirage` to update; CI uses `UV_FROZEN=1`). In the Claude Code sandbox the default uv
  cache is read-only; use `UV_CACHE_DIR=$PWD/.uv-cache` (gitignored). PyPI needs
  `pypi.org` and `files.pythonhosted.org` allowed.
- Check: `uv run pytest -q && uv run ruff check src tests && uv run mkdocs build --strict`.
- Feature branch + PR into `main`; no "Test plan" section in PR bodies.
- No real paths or Fileglancer keys in committed files (code, tests, docs, this file): they live in
  the gitignored `liconn-err.toml` (output `root`, data links, file shares) and `CLAUDE.local.md`
  (dataset locations, where results go). Tests and docs use made-up paths (`/data/lab/...`, `/path/to/...`).
- Real-data runs go under `root` (`analyze` without `--out`), including the reference datasets Mouse-A
  (blurry stripe at tile z ≈ 230–420) and Mouse-B (clean) that `tests/test_realdata.py` reads.
- `.git/config.lock` in this checkout is a sandbox placeholder; commands that write
  `.git/config` (remote add, set-upstream) need the sandbox disabled.

## Documentation policy

Docs change in the same commit as code; see `docs/contributing.md` for the change → page
mapping. `tests/test_docs.py` enforces metric columns, event kinds, scopes and CLI commands.

## Conventions

- Arrays are `(z, y, x)`; N5 tiles are transposed on read. BigStitcher affines are xyz.
- Whole-slice metrics derive from one windowed rfft2 per slice (`spectral.py`); the patch
  metrics add one batched FFT over 128 px patches. Keep new metrics to these two passes.
- Never read high correlation as "good": blurry neighbours correlate. Pair correlation
  with band-limited correlation and sharpness.
- Flagging thresholds live in `DetectConfig`, attribution rules in `attribution.py`; the rest are listed in
  `docs/developer.md` (Where the thresholds live).
- Give every detection change a causal form (trailing baselines, nothing from later slices): the aim is to
  run detection during acquisition.
