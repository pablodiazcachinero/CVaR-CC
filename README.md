# CVaR-CC: CVaR-CC: The CVaR–Chance-Constraint Approach

This repository contains the code used in the paper:  **"Convex Risk Control with Exact Probabilities: The CVaR–Chance-Constraint Approach"**

The framework implements several iterative root-finding methodologies to solve chance-constrained optimization problems reformulated via Conditional Value-at-Risk (CVaR).

---

## Overview

The framework is organized into two files:

- **`main.py`** → The entry point (main script). Run this file to execute experiments.  
- **`cvarcc_framework.py`** → Core library containing the implementation of the problems and methodologies.  

Both files must be in the **same folder** so that `main_experiments.py` can import the framework correctly.  

---

## ⚙️ Problems (from the paper)

- **prob1**: Linear chance constraint  
- **prob2**: Quadratic chance constraint  
- **prob3**: Blending problem chance constraint  
- **prob4**: Energy storage / reservoir management  

---

## 📐 Methodologies (from the paper)

1. **Unit-Slope** – basic root-finding with slope = 1  
2. **Secant** – root-finding with secant updates  
3. **Unit-Slope-AS** – active-set refinement with slope = 1  
4. **Secant-AS** – active-set refinement with secant updates  
5. **SAA** – Sample Average Approximation (baseline)  

---

## 🔢 Parameters

- `seeds`   : random seeds for reproducibility  
- `pf_vals` : probability levels \(p\)  
- `ne_vals` : number of sampled scenarios  

Each experiment corresponds to a unique combination of seed, probability level, and scenario count.

---

## 📊 Output

Results are saved in a CSV file whose name encodes the chosen problem and methodology, e.g.:  
