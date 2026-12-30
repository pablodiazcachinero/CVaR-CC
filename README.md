# A CVaR-calibrated convex framework for scenario-based reliability optimization: controlling failure probability and failure severity

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25493942.svg)](https://doi.org/10.5281/zenodo.25493942)

This repository contains the code used in the paper:  **"A CVaR-calibrated convex framework for scenario-based reliability optimization: controlling failure probability and failure severity"**. Published in *Reliability Engineering & System Safety* (2026), article: https://doi.org/10.1016/j.ress.2026.114141

The framework implements several iterative root-finding methodologies to solve chance-constrained optimization problems reformulated via Conditional Value-at-Risk (CVaR).

---

## Overview

The framework is organized into the following files:

- **`main.ipynb`** → The entry point. It contains a quick check and the script that runs the experiments.  
- **`analysis.ipynb`** → Generates the figures and tables of the paper from the stored results.  
- **`methods.py`** → Methodologies implemented in the paper.  
- **`solvers.py`**  → Auxiliary functions related to solvers.  
- **`experiment.py`** → Auxiliary functions to run experiments.  
- **`problems.py`** → Problems solved in the paper.  
- **`logger.py`** → Logger used in the methodology for debugging.  
- **`simulations/`** → Published results used by `analysis.ipynb` (see `simulations/README.md`).

The Python files must be in the **same folder** as the notebooks, and the notebooks must be run from that folder.  

---

## Installation

Create the environment and open JupyterLab from the folder of the repository:

```terminal
conda env create -f environment.yml
conda activate CVaR_CC
jupyter lab
```

The code has been tested on Windows. The environment can also be resolved on Linux, but the code has not been run there.

### Gurobi license

The published results were computed with Gurobi 13.0.2, the version set in `environment.yml`. Installing the package does not provide a full license. Without one, Gurobi uses a size-limited license:

- It is enough for the quick check, and for Problems 1, 2 and 3 with 1000 scenarios and the Unit-Slope-AS method.
- It is not enough for Problem 4 or for 5000 scenarios or more, which fail with `Model too large for size-limited license`.

Gurobi offers free academic licenses at https://www.gurobi.com/academia/academic-program-and-licenses/.

---

## Quick check: Problem 1 with the Unit-Slope-AS method

This is the first cell of `main.ipynb` and takes a few seconds:

```python
from experiment import ExperimentConfig, ExperimentRunner, make_problem

cfg = ExperimentConfig(seeds=[0], p_vals=[0.90], ne_vals=[1000], max_iter=1000)
r = ExperimentRunner(make_problem("prob1"), cfg).solve_instance(method=4, seed=0, p=0.90, ne=1000)
print(r["fobj"], r["H"], r["CC_prob"])
```

Expected values: objective ≈ -4.50552, H ≈ -4.1e-07 and reliability 0.901.

---

## Running the experiments

Select one problem and one methodology in the experiments cell of **`main.ipynb`**, then run it:

| `problem_name` | Problem |
|---|---|
| `"prob1"` | Linear chance constraint |
| `"prob2"` | Quadratic nonconvex chance constraint |
| `"prob3"` | Blending problem |
| `"prob4"` | Energy storage / reservoir management |

| `method` | Methodology |
|---|---|
| 1 | Bisection |
| 2 | Unit-Slope |
| 3 | Bisection-AS |
| 4 | Unit-Slope-AS |
| 5 | Sample Average Approximation (SAA) |

- Results are saved in `results/problem<name>/`, and the SAA solutions in `results/pickle/`. The CSV columns are described in `main.ipynb`.
- Runs already stored in the CSV are skipped, so an interrupted batch can be resumed. Move or delete the CSV to repeat them, for example after changing a tolerance.
- Problem 4 needs a larger initial bracket (`kappa_u = 1000`), which `main.ipynb` sets automatically.

Approximate time of all the published runs:

| Problem | Methods 1-4 | SAA |
|---|---|---|
| 1 | 2 h | 15 h |
| 2 | 11 h | 4 h |
| 3 | 3 h | 0.1 h |
| 4 | 29 h (method 4 only) | 30 h |

SAA has a limit of 10 hours per instance. Solutions that reach it may change between computers.

---

## Reproducing the figures and tables

Run `analysis.ipynb`. It reads the published results, so the experiments do not have to be repeated. Problems 1, 2 and 3 take less than a minute each, and Problem 4 between 10 and 20 minutes. Figures are saved in `simulations/figures/`.

Two variables in the second code cell change this behaviour:

- `DATA_DIR = "results"` reads the results of your own runs. The figures need all the methods they compare, and Problem 4 also needs `saa_result099.pkl`, which has to be copied from `simulations/problemprob4/`.
- `RERUN_SAA = True` solves SAA again instead of loading the stored solutions. Problems 1 and 2 may take up to 10 hours each.

---

## Citation

If you find this repository useful, please cite the paper and the code:

```latex
  @article{Collado2026CVaRCC,
    author = {Víctor Collado and Pablo Diaz-Cachinero and Roberto Mínguez},
    title = {A CVaR-calibrated convex framework for scenario-based reliability optimization: Controlling failure probability and failure severity},
    journal = {Reliability Engineering \& System Safety},
    year = {2026},
    pages = {114141},
    doi = {10.1016/j.ress.2026.114141}
  }

  @misc{2026CVaRCC,
    author = {Víctor Collado and Pablo Diaz-Cachinero and Roberto Mínguez},
    title = {Code: A CVaR-calibrated convex framework for scenario-based reliability optimization: controlling failure probability and failure severity},
    year = {2026},
    doi = {10.5281/zenodo.25493942}
  }
```

---

## Acknowledgements

This work has been supported by the following research projects:

- **ASTRAL** — *Algorithms for Stochastic Optimization Using Data-driven and Learning Analysis* (*Algoritmos para Optimización Estocástica Utilizando Análisis Basados en Datos y Aprendizaje*).  
  Grant PID2023-151013NB-I00 funded by MCIN/AEI/10.13039/501100011033 and by the European Union NextGenerationEU/PRTR.

  <img src="assets/funding_ASTRAL.jpg" alt="Algorithms for Stochastic Optimization Using Data-driven and Learning Analysis (ASTRAL). Logos: Ministerio de Ciencia e Innovación; Financiado por la Unión Europea NextGenerationEU; Plan de Recuperación, Transformación y Resiliencia; Agencia Estatal de Investigación. Ayuda PID2023-151013NB-I00 financiada por MCIN/AEI/10.13039/501100011033 y por la Unión Europea NextGenerationEU/PRTR" width="700">

- **TWINPEACS:RISK** — *Towards a digital TWIN for Physical and socio-Economic Analysis of Coastal Systems: Risk* (*Hacia un gemelo digital para el análisis físico y socioeconómico de sistemas costeros: Riesgo*).  
  Grant AIA2025-163820-C54 funded by MICIU/AEI/10.13039/501100011033.

  <img src="assets/funding_TWINPEACS_RISK.jpg" alt="TWINPEACS:RISK. Towards a digital TWIN for Physical and socio-Economic Analysis of Coastal Systems: Risk. Logos: Ministerio de Ciencia, Innovación y Universidades; Agencia Estatal de Investigación. Ayuda AIA2025-163820-C54 financiada por MICIU/AEI/10.13039/501100011033" width="700">

---

## Contact

This repository is under active development.  For questions, feedback, or suggestions, feel free to open an issue on GitHub or reach us directly at:  

- vicollad@est-econ.uc3m.es
- padiazc@est-econ.uc3m.es  
- rminguez@est-econ.uc3m.es  

