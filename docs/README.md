# Replication guide

Use this guide to reproduce the 22 tables and four figures in *At-Risk Transformation for U.S. Recession Prediction* and its appendix. The repository includes the code and reference results. The scripts download the empirical data from the original providers.

**Start each command block in the repository root**, the directory containing `scripts/` and `program_v04/`.

## 1. Set up the environment

We tested the package with CPython 3.13 on macOS with Apple Silicon. Allow 2.5 to 4 hours, 8 GiB of RAM, and 2 GiB of free disk space for a full run. No GPU or cluster is needed. We have not tested Linux or Windows.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Poppler. On macOS, use `brew install poppler` for the figure comparison tools. If XGBoost reports a missing `libomp` library, run `brew install libomp`.

```bash
cd program_v04
uv sync --locked
cd ..
uv pip install --python program_v04/.venv/bin/python xlrd==2.0.2
```

The extra `xlrd` dependency reads the historical New York Fed workbook during data acquisition.

## 2. Download and verify the data

```bash
program_v04/.venv/bin/python scripts/download_inputs.py
program_v04/.venv/bin/python scripts/verify_inputs.py
```

The downloader obtains 308 inputs. It retrieves the historical FRED-MD vintages and the USRECM recession indicator, and reconstructs the yield spread from the New York Fed workbook. It stops if a required snapshot has changed. These commands do not fit models.

- [Data downloads](data_downloads.md) lists the sources, dates, manual setup steps, and what to do if a file changes.
- [Input locations](input_locations.csv) gives the source URL, archive member, destination, and checksum for each file.
- [Data rights and access](data_rights.md) explains why the repository omits the raw data and which terms apply.

## 3. Run the replication

```bash
python3 scripts/run_replication.py
```

The script checks the repository and inputs, installs the locked environment, fits the models, and compares the outputs with the [reference results](../reference/output/). It records the outcome in `run_report.json`. The 50 files comprise 22 CSV tables, 22 LaTeX tables, and six figure PDFs. Figure 2 has three panels.

For separate main and appendix runs, see the [package instructions](../program_v04/README.md).

## 4. Regenerate tables and figures

After a successful full run, use these commands to regenerate and check the outputs without refitting models.

```bash
cd program_v04
.venv/bin/python -m program_v04.run_all --input-mode public --artifacts-only
cd ..
program_v04/.venv/bin/python scripts/compare_reference.py
```

The [table and figure guide](../program_v04/docs/ARTIFACTS.md) lists the commands and saved results for each output. [Intermediate data](intermediate_data.md) describes the files created by the full run.

## Repository layout

| Location | Contents |
| --- | --- |
| `program_v04/main/` | Main results, tables, and figures |
| `program_v04/appendix/` | Appendix results, simulations, tables, and figures |
| `program_v04/replication/` | Shared forecasting, data, and validation code |
| `program_v04/data/manifest.csv` | Input paths, checksums, shapes, and dates |
| `program_v04/uv.lock` | Locked Python dependencies |
| `program_v04/results/` | Numerical results created by the replication |
| `program_v04/output/` | Generated tables and figures |
| `reference/output/` | Reference tables and figures for comparison |
| [`docs/public_sources.json`](public_sources.json) | Download URLs and archive members |
| `scripts/` | Download, replication, and verification scripts |

## Verification and support

To check the distributed files against `REPOSITORY_MANIFEST.json` without estimating models, run `python3 scripts/check_repository.py`. See [Verification scope](verification.md) for the tests and comparison criteria.

If a required file changes, preserve the original checksum and vintage. Do not substitute `current.csv` or edit a checksum or result fingerprint to bypass a failed check. Contact [Minchul Shin](mailto:visiblehand@gmail.com) with the command, error message, operating system, Python version, and affected filename or checksum.

## Citation and supplementary material

Please cite the paper and the [replication software](../CITATION.cff). The [supplementary exercises](supplement/README.md) explore additional questions about the paper’s methods and results.
