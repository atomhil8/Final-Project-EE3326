# CellCheck — EV Battery Health Analytics & Remaining-Useful-Life Prediction

EE 3326 — Numerical and Scientific Data Analysis Using Python · Final Group Project · Team NN

CellCheck cleans lithium-ion cycling data, computes state of health (SOH) and
resistance growth, and predicts the remaining useful life (RUL) of NMC, LFP and
NCA cells and battery packs.

## Team

| Name | GitHub | Role |
|---|---|---|
| Adam Hill | atomhil8 | Project Manager / Integration Lead |
| Sean-Michael King | Sean-Michaels | Data Engineer |
| Fidel Salazar | salazarfidel370 | Numerical Methods Lead |
| Asaiah Hubbard | asaiahhubbard-ux | Software Architect (OOP Lead) |
| Marco Rueda | MRueda05 | Quality & Documentation Lead |

## Install

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Run

*Add instructions here once Part F is done (for example `python -m cellcheck.cli`).*

## Test

```bash
pytest -v
```

*Paste the final `pytest -v` output here for Milestone 3.*

## Project layout

```
notebooks/        project notebook (starter + autograder)
src/cellcheck/
  basics.py         Parts A & B
  numerics.py       Part C
  data_pipeline.py  Part D
  models.py         Part E
  cli.py            Part F
tests/            team pytest suite
data/             generated CSV files
docs/             UML diagram and final presentation
```

## Results

*Add plots and key numbers here.*

## Video

*Add the project video link here for Milestone 4.*
