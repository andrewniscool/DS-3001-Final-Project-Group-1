# DS 3001 Semester Project

Fork this repository once for your team and use the fork as the single record of your semester project.

## Project information

- **Project title:** NYC rideshare demand
- **Team members:** [Replace with names]
- **Repository URL:** https://github.com/andrewniscool/project_template

## Repository structure

```text
.
├── README.md
├── notebook.ipynb
├── final_report.docx
└── data/
    └── README.md
```

- `notebook.ipynb` is the primary notebook. It runs from beginning to end
  and reproduce the results reported in `final_report.docx`.
- `final_report.docx` is the required report template. Complete it without
  changing the filename.
- `data/` contains the data needed to reproduce the analysis or instructions
  for obtaining data that cannot be included in the repository.

## Getting started

1. Fork this repository and clone your team's fork.
2. Replace the project-information placeholders above and in `notebook.ipynb`.
3. Add your data or complete access instructions in `data/README.md`.
4. Develop the complete analysis in `notebook.ipynb` using regular,
   descriptive Git commits.
5. Complete `final_report.docx` from the included template and keep it in the
   repository.

## Before submission

- Restart the notebook kernel and run every cell from beginning to end.
- Confirm that the report links to the repository, `notebook.ipynb`, and the
  data or stable data-access instructions.
- Confirm that all required project files are committed and pushed.


## Current project work

This fork contains the work migrated from `CS-3001-Final-Project`, including
the weather joins and plots that had not yet been committed there. The original
repository was left intact. Its full working notes are preserved in
[README.project.md](README.project.md).

- Start with [notebook.ipynb](notebook.ipynb). It keeps the class template's
  sections and runs the existing descriptive analysis on the included processed
  data. It also checks and summarizes the saved LGA/JFK weather joins.
- [final_report.docx](final_report.docx) is the original, unchanged class report
  template. The report, modeling, and evaluation still need to be completed.
- [data/README.md](data/README.md) documents included data, source URLs, and
  rebuild steps. Large trip intermediates and raw weather CSVs were copied
  locally but remain ignored by Git.
- `notebooks/01_inspect_january.ipynb` through `05_weather.ipynb` preserve all
  five original notebooks, including the detailed preprocessing pipeline.
- `reports/` preserves data-quality reports, plots, and plotted CSV values.
- `templates/` preserves untouched copies of the class notebook, README, and
  data README. The class report template remains at the required root filename.

### Run the primary notebook

Use Python 3.13 (the original environment used Python 3.13.7). From this repo:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Open `notebook.ipynb`, select this repo's `.venv` kernel, restart it, and run
every cell. The included processed datasets are sufficient; no raw download is
needed for this notebook. It regenerates `reports/figures/2025/`. Python virtual
environments are machine-specific and were not copied from the old repository.

Current scope is January, April, July, and October 2025 (773,424 zone-hours).
These are recorded pickups, not all ride requests. Weather measurements have
missing values, especially October precipitation; the notebook displays this
coverage rather than replacing unknown measurements with zeros. Modeling and
evaluation sections remain explicitly unfinished, and the notebook does not
claim final model results. Fill in the team names and review the AI disclosure
before submission.
