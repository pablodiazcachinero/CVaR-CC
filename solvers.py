from __future__ import annotations

import numpy as np
from pyomo.environ import (
    ConcreteModel,
    Constraint,
    NonNegativeReals,
    Objective,
    Param,
    Reals,
    SolverFactory,
    Var,
    minimize,
    value,
)

# ====================================
# Solvers and VaR/CVaR LP Calculation
# ====================================

def gurobi_solve(model, tee: bool=False):
    s = SolverFactory('gurobi')
    s.options['Threads']        = 0
    s.options['NodeLimit']      = 1000000000
    s.options['TimeLimit']      = 36000
    s.options['MIPFocus']       = 1
    s.options['Presolve']       = 2
    s.options['NumericFocus']   = 3
    s.options['Method']         = -1
    s.options['MipGap']         = 0.0
    s.options['OptimalityTol']  = 1e-6
    return s.solve(model, tee=tee)

def ipopt_solve(model, tee: bool=False):
    s = SolverFactory('ipopt')
    return s.solve(model, tee=tee)

# The CVaR/VaR values can be computed either by solving the LP implemented in the following class (VarCvarLPCache) 
# or via the sorting-based procedure proposed in the paper.

class VarCvarLPCache:
    """
    Build the VaR/CVaR LP only once (fixed size n) and allow 
    repeated solves for different g_vals by updating a Param.
    """
    def __init__(self, n: int, alpha: float):
        self.n = int(n)
        self.alpha = float(alpha)
        p = 1.0 / max(1, n)

        m = ConcreteModel()
        m.I = range(n)
        m.g = Param(m.I, initialize={i: 0.0 for i in m.I}, mutable=True)
        m.eta = Var(domain=Reals)
        m.z   = Var(m.I, domain=NonNegativeReals)
        m.obj = Objective(expr=m.eta + p/(1 - alpha) * sum(m.z[i] for i in m.I), sense=minimize)
        m.cons = Constraint(m.I, rule=lambda mm, i: mm.z[i] + mm.eta >= mm.g[i])  # z >= g - eta
        self.model = m

    def solve(self, g_vals: np.ndarray) -> tuple[float, float]:
        g_vals = np.asarray(g_vals, dtype=float)
        if len(g_vals) != self.n:
            raise ValueError(f"VarCvarLPCache size mismatch: expected {self.n}, got {len(g_vals)}")
        for i, gi in enumerate(g_vals):
            self.model.g[i] = float(gi)
        gurobi_solve(self.model, tee=False)
        return float(value(self.model.eta)), float(value(self.model.obj))