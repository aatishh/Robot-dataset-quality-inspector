# Robot Dataset Quality Inspector (RDQI)

RDQI is a Python tool that finds integrity and quality problems in robot
demonstration datasets before they are used for machine learning or imitation
learning. It checks the data with eight rules, saves a CSV and a JSON report, and
shows the saved reports in a dashboard. It never changes the source data.

![Dashboard with the report on the real dataset](docs/dashboard-real.png)

## How it is organised

| Path | What it does |
|---|---|
| `src/loader.py` | Reads the dataset and its metadata |
| `src/validators.py` | Rules R01 to R08 |
| `src/report.py` | Saves the two reports and reads them back |
| `src/cli.py` | The command |
| `src/inspect_data.py` | Prints basic facts about the dataset |
| `app.py` | The dashboard |
| `tests` | Automatic tests, and the check on data with known problems |
| `data/raw` | The downloaded dataset (not in git) |
| `data/corrupted` | Copies with problems added on purpose (not in git) |
| `reports` | The saved reports |
| `docs` | The screenshots in this file |

## Install

```sh
git clone https://github.com/aatishh/robot-dataset-quality-inspector.git
cd robot-dataset-quality-inspector
```

You need Python 3.12 or newer. Check yours with `python3 --version`. If it is older,
such as the Python that comes with a Mac, install a newer one and use its name, such
as `python3.14`, instead of `python3` in the `venv` command. Tested with Python 3.14.0
on macOS (Apple silicon).

Run every command in this file from the project folder.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If the `venv` command fails with an `ensurepip` error, your Python may be a shortcut
to another location (this happens with some `uv` installs). Use its real path, then
continue with the `source` command:

```sh
rm -rf .venv
"$(python3.14 -c 'import os, sys; print(os.path.realpath(sys.executable))')" -m venv .venv
```

In a new terminal, run `source .venv/bin/activate` again before the other commands.

## Download the data

```sh
curl -fL -o data/raw/pusht.parquet https://huggingface.co/datasets/lerobot/pusht/resolve/main/data/chunk-000/file-000.parquet
curl -fL -o data/raw/info.json https://huggingface.co/datasets/lerobot/pusht/raw/main/meta/info.json
```

To print basic facts about the dataset:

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

The two files always belong together. If either one cannot be saved, both old
reports are kept.

Optional settings:

| Setting | Default | Meaning |
|---|---|---|
| `--time-tolerance` | 0.02 | Allowed timing difference between frames in seconds, zero or more |
| `--mad-cutoff` | 3.5 | A higher MAD score gives a warning, must be above zero |

### Exit codes

Type `echo $?` right after the command to see its exit code.

| Code | Meaning |
|---|---|
| 0 | No errors found. There may be warnings. |
| 1 | At least one error found, including a missing required column. Both reports are created. |
| 2 | The run failed: a file, the metadata or a setting cannot be used, or something unexpected happened. The message says whether a new report was created. |

### Rules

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

The frame rate and the list lengths come from `info.json`. R08 uses the score
`0.6745 x distance from the median / MAD`, where MAD is the median of all those
distances. If MAD is zero, that number is skipped and the report says so.

Row numbers in the messages start at 0. One frame with several findings counts as
one affected frame.

## Check the tool on data with known problems

This copies the real dataset, adds known problems to the copies, runs the command and
shows expected against found for every rule. It never changes `data/raw`.

```sh
python tests/check_corrupted_data.py
```

The copies go to `data/corrupted` and the reports to `reports/corrupted`. The dashboard
needs these copies for the plots of the corrupted reports.

## Open the dashboard

```sh
python -m streamlit run app.py
```

Your browser opens http://localhost:8501. Only your own computer can open the page.
Press Ctrl+C in the terminal to stop it.

The dashboard shows saved reports and does not run the checks. Choose the real, the
corrupted or the missing column report at the top. The filters change only the table.
The plots leave a gap where a value cannot be drawn and say how many were left out.

![Dashboard with the report on the corrupted copy](docs/dashboard-corrupted.png)

## Run the tests

The tests use small made up data, so the download is not needed for them.

```sh
python -m pytest -q
```

## Results

With the default settings:

| Data | Rows | Episodes | Errors | Warnings | Exit code |
|---|---|---|---|---|---|
| Real PushT dataset | 25,650 | 206 | 0 | 0 | 0 |
| Copy with problems added on purpose | 25,649 | 206 | 27 | 3 | 1 |
| Copy without the `action` column | 25,650 | 206 | 1 | 0 | 1 |

The expected findings for the copies were written down before the command existed. All
31 were found, with the right episode, frame and field, and nothing else was reported.

No findings means that these rules found nothing. It does not prove that the dataset
is perfect.

## Limits

- Video is not downloaded or checked.
- A small delay on every frame can stay within the tolerance and add up without
  being flagged. For example, 0.01 seconds extra on each of 160 steps makes an
  episode 1.6 seconds too long, with no finding.
- Frames absent before the first or after the last frame of an episode are not noticed.
- Negative timestamps are not flagged if the time between frames is correct.
- A time tolerance of exactly 0 also flags tiny rounding differences from the way
  decimal numbers are stored.
- `action` and `observation.state` must be flat lists, with a shape such as `[2]`.
- The dashboard shows the three reports in this project, not any report you choose.

## License

The code in this project is by Satwik Tiwari, under the MIT license in
[LICENSE](LICENSE). The dataset is not part of it and has its own credit below.

## Dataset credit

PushT, published by LeRobot at https://huggingface.co/datasets/lerobot/pusht under the
MIT license, as stated on the dataset page. The dataset is not included here.

- Original project: https://diffusion-policy.cs.columbia.edu/
- Paper: Chi et al., "Diffusion Policy: Visuomotor Policy Learning via Action
  Diffusion", https://arxiv.org/abs/2303.04137v5
