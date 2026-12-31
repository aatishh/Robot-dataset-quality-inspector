# Robot Dataset Quality Inspector (RDQI)

A Python tool to find integrity and quality problems in robot demonstration
datasets before they are used for machine learning or imitation learning.

## Status

Only the first stage (RDQI-001A) is done: project setup, data download and a
script that prints basic facts about the dataset. The quality checks, reports,
command line tool, tests and dashboard are not built yet.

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

## Dataset credit

PushT, published by LeRobot at https://huggingface.co/datasets/lerobot/pusht
(MIT license, as stated on the dataset page).

- Original project: https://diffusion-policy.cs.columbia.edu/
- Paper: https://arxiv.org/abs/2303.04137v5
