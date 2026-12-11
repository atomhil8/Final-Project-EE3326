# CellCheck — EV Battery Health Analytics & Remaining-Useful-Life Prediction

EE 3326 — Numerical and Scientific Data Analysis Using Python · Final Group Project · Team 6

CellCheck analyzes lithium-ion battery cycling data to track state of health (SOH), resistance growth, and remaining useful life (RUL). The project models NMC, LFP, and NCA cells and uses the results to help plan battery maintenance.

## Features

- Cleans cycling data, including duplicate records, missing measurements, zero capacities, and sensor spikes.
- Calculates cell health and summarizes results by chemistry.
- Fits degradation curves and predicts the cycle at which a cell reaches end of life.
- Models cell histories, battery packs, and fleets with Python classes.
- Produces a fleet report and a replacement plan.

## Team

| Name | GitHub | Role |
|---|---|---|
| Adam Hill | atomhil8 | Project Manager / Integration Lead |
| Sean-Michael King | Sean-Michaels | Data Engineer |
| Fidel Salazar | salazarfidel370 | Numerical Methods Lead |
| Asaiah Hubbard | asaiahhubbard-ux | Software Architect (OOP Lead) |
| Marco Rueda | MRueda05 | Quality & Documentation Lead |

## Installation

From the `ee3326-cellcheck-teamNN` project folder, create a Python environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Or on macOS or Linux:

```bash
source .venv/bin/activate
```

Then install the dependencies:

```bash
pip install -r requirements.txt
pip install -e .
```

## Run the notebook

Start Jupyter from the project folder:

```bash
jupyter notebook
```

Open `notebooks/EE3326_Final_Project_P4_CellCheck (3).ipynb`, then select **Kernel → Restart & Run All**. The notebook generates the dataset, runs the Parts A–F checks, and demonstrates the fleet report and replacement plan.

## Testing

The notebook’s required Parts A–F checks earned **35/35** in a local run of its code cells.

Run the separate team test suite from the project folder:

```bash
pytest -v
```

Final `pytest` result:

## Results

In the notebook’s generated fleet, cell C03 had approximately **76.3% SOH** at cycle 600 and was classified as **End-of-Life**. The replacement plan recommended replacing it now. Results are based on the project’s generated dataset.

## Project layout

```text
notebooks/         Project notebook and autograder
src/cellcheck/
  basics.py        Parts A and B
  numerics.py      Part C
  data_pipeline.py Part D
  models.py        Part E
  cli.py           Part F
tests/             Team pytest suite
```

## Video

[Watch the CellCheck project video](https://1drv.ms/v/c/0d1ab15d43f71df8/IQBDPa_3r845RZ975mNWMGZpAfatyRrwQqRtscRSPFYA-xc?e=Pojac0)
