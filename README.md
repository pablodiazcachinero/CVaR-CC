# CVaR-CC: The CVaR–Chance-Constraint Approach

This repository contains the code used in the paper:  **"Convex Risk Control with Exact Probabilities: The CVaR–Chance-Constraint Approach"**. Link to the prepint: https://e-archivo.uc3m.es/entities/publication/c632e253-ed20-4bc4-b719-673f5fb512e3

The framework implements several iterative root-finding methodologies to solve chance-constrained optimization problems reformulated via Conditional Value-at-Risk (CVaR).

---

## Overview

The framework is organized into two files:

- **`main.ipynb`** → The entry point (main script). Run this file to execute experiments.  
- **`cvarcc_framework.py`** → Core library containing the implementation of the problems and methodologies.  

Both files must be in the **same folder** so that `main.ipynb` can import the framework correctly.  

---

## Usage Example: Solving problem 2 using Unit-Slope-AS method

Edit **`main.ipynb`** to select one problem and one methodology, then run it.

```python
# =================================================
# main.ipynb
# Date: 18/08/25
# Authors: Pablo Diaz-Cachinero and Roberto Mínguez
# =================================================

# =================================================
#  This script runs the numerical experiments for the CVaR-CC paper. 
#  It allows choosing one of the four test problems and one of the 
#  five methodologies, then iterates over different seeds, probability levels, 
#  and scenario sizes.
#
#  Problems available (from the paper):
#   - "prob1": Linear chance constraint
#   - "prob2": Quadratic chance constraint
#   - "prob3": Blending problem chance constraint
#   - "prob4": Energy storage / reservoir management problem
#
#  Methodologies available (from the paper):
#   - 1: Unit-Slope
#   - 2: Secant
#   - 3: Unit-Slope-AS   
#   - 4: Secant-AS       
#   - 5: SAA           
#
#  Note: only ONE problem and ONE methodology can be selected at a time.
#
#  Parameters:
#   - seeds     : random seeds for reproducibility
#   - pf_vals   : values of the probability level p
#   - ne_vals   : number of scenarios
#
#  The results will be saved in a CSV file whose name encodes the 
#  problem and methodology chosen
#
#  CSV output columns:
#   - method : ID of the solution methodology (1–5)
#   - problem: Problem instance name ("prob1"–"prob4")
#   - seed   : Random seed for reproducibility
#   - pf0    : Target probability level p
#   - ne     : Number of sampled scenarios
#   - fobj   : Optimal objective value
#   - x1, x2 : Decision variables (or aggregated solution components)
#   - VaR    : Value-at-Risk 
#   - CVaR   : Conditional Value-at-Risk 
#   - slope  : Approximate derivative, computed as Δη / Δκ 
#   - iters  : Number of iterations (n) performed by the method
#   - time_s : Total runtime (in seconds)
# =================================================

%reset -sf
from cvarcc_framework import make_problem, ExperimentConfig, ExperimentRunner

# Select problem and methodology
problem_name = "prob2"   # "prob1" | "prob2" | "prob3" | "prob4"
method       = 3         # 1, 2, 3, 4 or 5

# Seeds for reproducibility
seeds        = [0, 1, 2, 3, 4]

# Probability levels
pf_vals      = [0.9, 0.95, 0.99]

# Number of scenarios
ne_vals      = [1000, 5000, 10000, 50000]

# Configuration object: 
cfg = ExperimentConfig(seeds=seeds, pf_vals=pf_vals, ne_vals=ne_vals, csv_path=f"RESULTS_{problem_name}_method_{method}.csv")

# Build the selected problem
prob = make_problem(problem_name)

# Create runner and execute experiments
runner = ExperimentRunner(prob, cfg)
runner.run(method=method)
```
---

## Versions

The experiments were executed using Python 3.12.10 (packaged by conda-forge, main, Apr 10 2025, 22:19:24, Clang 18.1.8), with NumPy 2.2.5, Pyomo 6.9.2, Gurobi 12.0.1, and IPOPT 3.14.17.0.

---

## Citation

If you find this repository useful, please cite it as:

```latex
  @misc{diazminguezcvarcc2025,
    author = {Pablo Diaz-Cachinero and Roberto Mínguez},
    title = {CVaR-CC: The CVaR–Chance-Constraint Approach},
    year = {2025},
    url = {https://github.com/pablodiazcachinero/CVaR-CC}
  }
```

---

## Contact

This repository is under active development.  For questions, feedback, or suggestions, feel free to open an issue on GitHub or reach us directly at:  

- padiazc@est-econ.uc3m.es  
- vicollad@est-econ.uc3m.es
- rminguez@est-econ.uc3m.es  

