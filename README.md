# Robot Dataset Quality Inspector (RDQI)

A Python tool to find integrity and quality problems in robot demonstration
datasets before they are used for machine learning or imitation learning.

## Status

Done: setup and dataset overview (RDQI-001A), quality checks R01 to R08
(RDQI-001B), and the command with its two reports (RDQI-001C). The dashboard is
not built yet.

## Install

You need Python 3.12 or newer. Tested with Python 3.14.0 on macOS (Apple silicon).
Run every command from this project folder. If your Python has another name, such
as `python3.14`, use that name in the first command.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If the first command fails with an `ensurepip` error, your Python may be a shortcut
to another location (this happens with some `uv` installs). Use its real path:

```sh
rm -rf .venv
"$(python3.14 -c 'import os, sys; print(os.path.realpath(sys.executable))')" -m venv .venv
```

## Download the data

```sh
curl -fL -o data/raw/pusht.parquet https://huggingface.co/datasets/lerobot/pusht/resolve/main/data/chunk-000/file-000.parquet
curl -fL -o data/raw/info.json https://huggingface.co/datasets/lerobot/pusht/raw/main/meta/info.json
```

The data files are not stored in git.

## Look at the dataset

```sh
python -m src.inspect_data
```

## Check the dataset

```sh
python -m src.cli --input data/raw/pusht.parquet --metadata data/raw/info.json --output-dir reports
```

This prints a short summary and saves two files in the output folder:

- `quality_issues.csv` has one line per finding. With no findings it has only the
  column names.
- `summary.json` has the totals, the rules that ran, anything skipped and why, the
  settings used, and what was not checked.

Optional settings:

| Setting | Default | Meaning |
|---|---|---|
| `--time-tolerance` | 0.02 | Allowed timing difference between frames in seconds, zero or more |
| `--mad-cutoff` | 3.5 | A higher MAD score gives a warning, must be above zero |

Exit codes (type `echo $?` right after the command to see it):

| Code | Meaning |
|---|---|
| 0 | No errors found. There may be warnings. |
| 1 | At least one error found, including a missing required column. Both reports are created. |
| 2 | The run failed: a file, the metadata or a setting cannot be used, or something unexpected happened. The message says whether a new report was created. |

### What the checks look for

| Rule | Severity | What it reports |
|---|---|---|
| R01 | error | A required column is missing. The other rules do not run. |
| R02 | error | An episode or frame number is empty, negative, not whole or too large |
| R03 | error | Extra copies of a frame inside one episode |
| R04 | error | A gap between frame numbers inside one episode |
| R05 | error | An invalid timestamp, or wrong time between two frames |
| R06 | error | `observation.state` has the wrong length, or missing or invalid values |
| R07 | error | `action` has the wrong length, or missing or invalid values |
| R08 | warning | A number far from the dataset median. It is unusual, not proven wrong. |

Row numbers in the messages start at 0. One frame with several findings counts as
one affected frame.

### Limits

- A small delay on every frame can stay within the tolerance and add up without
  being flagged. For example, 0.01 seconds extra on each of 160 steps makes an
  episode 1.6 seconds too long, with no finding.
- Negative timestamps are not flagged if the time between frames is correct.
- A time tolerance of exactly 0 also flags tiny rounding differences from the way
  decimal numbers are stored.
- Video is not downloaded or checked.

## Check the tool on data with known problems

This copies the real dataset, adds known problems to the copy, runs the command and
shows expected against found for every rule. It never changes `data/raw`.

```sh
python tests/check_corrupted_data.py
```

The copies go to `data/corrupted` and the reports to `reports/corrupted`.

## Run the tests

The tests use small made up data, so the download is not needed for them.

```sh
python -m pytest -q
```

## Dataset credit

PushT, published by LeRobot at https://huggingface.co/datasets/lerobot/pusht
(MIT license, as stated on the dataset page).

- Original project: https://diffusion-policy.cs.columbia.edu/
- Paper: https://arxiv.org/abs/2303.04137v5
