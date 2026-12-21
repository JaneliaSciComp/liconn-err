# Running on a cluster

A workstation handles a dataset of about 30 stacks. Hundreds of stacks belong
on a compute cluster. The analysis splits cleanly: each stack is measured on
its own, so stacks can go to separate jobs, and the report is written once at
the end.

The example below is for LSF (`bsub`), which is what it was run on. The same
three steps work on Slurm or any other scheduler: only the submit lines
change.

## How much it takes

At the default level (`--level 2`, 4× downsampled in xy) the analysis gets
through about 5 slices per core-second. So a job needs roughly

    stacks × slices per stack ÷ 5 core-seconds

A 4096 × 2560 × 2501 stack is about 8 core-minutes. Two datasets of 921
stacks in all, 7221 and 8900 slices deep, took about 380 core-hours. Memory
is small: slices are streamed, so 2 to 4 GB per worker is enough.

Each worker reads one stack at a time from storage. Many chunks at once can
load a shared filesystem heavily, so limit how many run together (step 2).

## 1. Split the stacks into chunks

Write one file per chunk, each a comma-separated list of stack ids (the
`setup` ids of the dataset.xml). Chunks of 70 to 80 stacks finish in about an
hour with 13 to 15 workers.

```bash
XML=/path/to/sample/dataset.xml
OUT=/path/to/results/sample/s2
mkdir -p chunks logs
python - "$XML" <<'PY'
import sys
from liconn_err.dataset import Dataset
ids = sorted(Dataset.from_xml(sys.argv[1]).tiles)   # stack ids need not start at 0
for k in range(0, len(ids), 75):
    open(f"chunks/part_{k // 75:02d}.txt", "w").write(",".join(map(str, ids[k:k + 75])))
PY
```

Check that no chunk file is empty: an empty `--tiles` means every stack.

## 2. Submit one job per chunk

Each job analyzes its stacks and writes no report (`--no-report`): the chunks
share one output directory, and the report is written once they are all done.
With `--threads 2`, ask for 2 cores per worker.

```bash
W=13                                        # workers per job
bgadd -L 4 /liconn-err                      # at most 4 chunk jobs at once
ids=()
for f in chunks/part_*.txt; do
  id=$(bsub -g /liconn-err -n $((2 * W)) -W 3:00 -o "logs/%J.log" \
        liconn-err analyze "$XML" --out "$OUT" --tiles "$(cat "$f")" \
        --workers $W --threads 2 --no-report \
       | sed -n 's/^Job <\([0-9]*\)>.*/\1/p')
  ids+=("done($id)")
done
```

A chunk that is interrupted can be submitted again as it is: stacks whose
metrics are complete are skipped.

## 3. Submit the report job

One more job waits for all the chunks, then runs `analyze` over every stack.
It finds them all done, so it does no measuring: it lists every stack in
`run.json` and writes the report. Chunk jobs that finish at the same moment
can drop each other's stacks from `run.json`; this job puts the list right.

```bash
dep=$(printf ' && %s' "${ids[@]}"); dep=${dep# && }
bsub -n 4 -W 2:00 -w "$dep" -o "logs/report_%J.log" \
  liconn-err analyze "$XML" --out "$OUT" --workers 2 --threads 2
```

The report job reads the full-resolution images again for the
[cause check](detection.md#cause-check-imaging-error-sample-or-tissue) (up to 300 flagged ranges) and draws
the pictures. On the two datasets above that took 80 to 95 minutes each on 3
cores; later reports reuse the saved check results and take about half that.

To also check the seams between stacks, add a job after it:
`liconn-err seams "$OUT" --workers 8` ([CLI](reference/cli.md)).

## What you get

In the output directory:

- `report.html`: the interactive report; open it in a browser.
- `summary.md` and `events.json`: the same results as text and as data.
- `metrics/`: the per-slice measurements, one CSV per stack.
- `thumbs/` and `volumes/`: the pictures and the error overlays the report uses.

With a shared output `root` in the [config file](data.md#local-configuration)
instead of `--out`, each dataset gets its own directory under it, and
`ROOT/index.html` lists every analysis.

## Good practice

- Run the jobs from a copy of the code that will not change while they run
  (a tagged install, or a copy of `src/` on `PYTHONPATH`): switching branches
  in a checkout changes what a queued job runs.
- Keep job scripts and logs outside the repository.
- Try a few stacks first (`--tiles` with the first three ids of a chunk file) and open its report before
  submitting the rest.
