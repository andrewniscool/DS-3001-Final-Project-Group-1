"""Run the existing trip cleaning and hourly demand notebooks for one month."""

import argparse
import json
import os
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]


def run_notebook(name, month):
    path = ROOT / "notebooks" / name
    notebook = json.loads(path.read_text())
    namespace = {"__name__": "__main__"}
    for index, cell in enumerate(notebook["cells"], start=1):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        source = re.sub(r'^MONTH = "\d{4}-\d{2}"$', f'MONTH = "{month}"', source, flags=re.M)
        exec(compile(source, f"{path.name}:cell {index}", "exec"), namespace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("month", help="Month in YYYY-MM format")
    args = parser.parse_args()
    if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", args.month):
        parser.error("Use YYYY-MM")

    os.chdir(ROOT)
    run_notebook("01_process_trips.ipynb", args.month)
    run_notebook("02_hourly_demand.ipynb", args.month)


if __name__ == "__main__":
    main()
