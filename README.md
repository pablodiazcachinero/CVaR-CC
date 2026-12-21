# A CVaR-calibrated convex framework for scenario-based reliability optimization: controlling failure probability and failure severity

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25493942.svg)](https://doi.org/10.5281/zenodo.25493942)

This repository contains the code used in the paper:  **"A CVaR-calibrated convex framework for scenario-based reliability optimization: controlling failure probability and failure severity"**. Link to the prepint: https://e-archivo.uc3m.es/entities/publication/c632e253-ed20-4bc4-b719-673f5fb512e3

The framework implements several iterative root-finding methodologies to solve chance-constrained optimization problems reformulated via Conditional Value-at-Risk (CVaR).

---

## Overview

The framework is organized into the following files:

- **`main.ipynb`** → The entry point (main script). Run this file to execute experiments.  
- **`methods.py`** → Methodologies implemented in the paper.  
- **`solvers.py`**  → Auxiliarly functions related to solvers.  
- **`experiment.py`** → Auxiliarly functions to run experiments.  
- **`problems.py`** → Problems solved in the paper.  
- **`logger.py`** → Logger used in the methodology for debugging.

The files must be in the **same folder** so that `main.ipynb` can import the framework correctly.  

---

## Usage Example: Solving problem 2 using Unit-Slope-AS method

Edit **`main.ipynb`** to select one problem and one methodology, then run it.

```python
# =================================================
# main.ipynb
# Date: 17/09/26
# Authors: Víctor Collado, Pablo Diaz-Cachinero and Roberto Mínguez
# =================================================

# =================================================
#  This script runs the numerical experiments for the CVaR-calibrated paper. 
#  It allows choosing one of the four test problems and one of the 
#  five methodologies, then iterates over different seeds, probability levels, 
#  and scenario sizes.
#
#  Problems available (from the paper):
#   - "prob1": Linear chance constraint
#   - "prob2": Quadratic nonconvex chance constraint
#   - "prob3": Blending problem chance constraint
#   - "prob4": Energy storage / reservoir management problem
#
#  Methodologies available (from the paper):
#   - 1: Bisection (Algorithm 1)
#   - 2: Unit-Slope (Algorithm 2)
#   - 3: Bisection-AS (Algorithm 1-3)
#   - 4: Unit-Slope-AS (Algorithm 4)       
#   - 5: SAA           
#
#  Note: only ONE problem and ONE methodology can be selected at a time.
#
#  Parameters:
#   - seeds     : random seeds for reproducibility
#   - p_vals   : values of the probability level p
#   - ne_vals   : number of scenarios
#
#  The results will be saved in a CSV file whose name encodes the 
#  problem and methodology chosen
#
#  CSV output columns:
#   - method  : ID of the solution methodology (1–5)
#   - problem : Problem instance name ("prob1"–"prob4")
#   - seed    : Random seed for reproducibility
#   - p       : Target probability level p
#   - ne      : Number of sampled scenarios
#   - fobj    : Optimal objective value
#   - x1, x2  : Decision variables (or aggregated solution components)
#   - H       : Calibration signal function (quantile) 
#   - CVaR    : Conditional Value-at-Risk 
#   - slope   : Approximate derivative, computed as ΔH / Δκ 
#   - iters   : Number of iterations (n) performed by the method
#   - time_s  : Total runtime (in seconds)
#   - nvars   : Total number of variables
#   - ncons   : Total number of constraints
#   - CC_prob : Empirical chance constraint probability
#   - kappa   : Calibration parameter
#   - VaR     : Value-at-Risk 
# =================================================

%reset -sf

import os

from experiment import ExperimentConfig, ExperimentRunner, make_problem

# Select problem and methodology
problem_name = "prob1"   # "prob1" | "prob2" | "prob3" | "prob4"
method       = 4         # 1, 2, 3, 4 or 5
method_name = {1: "Bisection", 2: "Unit-Slope", 3: "Bisection_AS", 4: "Unit-Slope_AS", 5: "SAA"}

# Seeds for reproducibility
seeds        = [0, 1, 2, 3, 4]

# Probability levels
pf_vals      = [0.90, 0.95, 0.99]

# Number of scenarios
ne_vals      = [1000, 5000, 10000, 50000]

folder_path = f"results/problem{problem_name}"
os.makedirs(f"{folder_path}", exist_ok=True)
# Configuration object: 
cfg = ExperimentConfig(
    seeds=seeds, 
    p_vals=pf_vals,
    ne_vals=ne_vals,
    csv_path=f"{folder_path}/RESULTS_{problem_name}_method_{method_name[method]}.csv", 
    logger=True,
    kappa_l=0.0,
    kappa_u=1.0,
    eps_h=1e-6,
    eps_k=1e-6,
    theta_min=1e-3,
    max_iter=1000,
    )

# Build the selected problem
prob = make_problem(problem_name)

# Create runner and execute experiments
runner = ExperimentRunner(prob, cfg)
runner.run(method=method)
```
---

## Versions

The experiments were executed using the `environment.yml` file available in the repository. To create the environment use:

```terminal
conda env create -f environment.yml
```


---

## Citation

If you find this repository useful, please cite it as:

```latex
  @misc{2026CVaRCC,
    author = {Víctor Collado and Pablo Diaz-Cachinero and Roberto Mínguez},
    title = {Code for 'A CVaR-calibrated convex framework for scenario-based reliability optimization: controlling failure probability and failure severity'},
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

