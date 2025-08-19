# =================================================
# cvarcc_framework.py 
# Date: 18/08/25
# Authors: Pablo Diaz-Cachinero and Roberto Mínguez
# =================================================

from __future__ import annotations
import time, csv, pathlib, contextlib, io
from dataclasses import dataclass
from typing import Dict, Tuple, Any, Optional, List, Iterable
import numpy as np
from pyomo.environ import (
    ConcreteModel, Var, NonNegativeReals, Reals, Constraint, Binary, Param,
    Objective, minimize, value, SolverFactory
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
    s.options['OptimalityTol']  = 1e-9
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

    def solve(self, g_vals: np.ndarray) -> Tuple[float, float]:
        g_vals = np.asarray(g_vals, dtype=float)
        if len(g_vals) != self.n:
            raise ValueError(f"VarCvarLPCache size mismatch: expected {self.n}, got {len(g_vals)}")
        for i, gi in enumerate(g_vals):
            self.model.g[i] = float(gi)
        gurobi_solve(self.model, tee=False)
        return float(value(self.model.eta)), float(value(self.model.obj))


# ==========================
# Utilities
# ==========================

def _all_indices(problem: "BaseProblem"):
    """Return range of all scenario indices for the loaded problem."""
    if getattr(problem, "ne", None) is not None:
        return range(problem.ne)
    if getattr(problem, "S",  None) is not None:
        return range(problem.S)
    raise RuntimeError("Problem does not expose scenario size via .ne or .S")


# ==========================
# Base interface
# ==========================

class BaseProblem:
    """
    Abstract base class for all stochastic optimization problems considered in the paper.

    This class defines the common interface (hooks) that every specific problem 
    (prob1, prob2, prob3, prob4) must implement in order to be used with the 
    different methodologies (Unit-Slope, Secant, Unit-Slope-AS, Secant-AS, SAA).  
    """
    name: str = "base"

    # Must set self.ne or self.S and sample all random data used later
    def sample_random(self, seed: int, ne: int):
        """
        Generate random samples (scenarios) for the problem.
        """
        raise NotImplementedError

    # Common hooks:
    def deterministic_avg(self) -> Dict[str, Any]:
        """
        Solve the deterministic approximation of the problem.
        """
        raise NotImplementedError

    def SolveMaster(self, Omega: Iterable[int], kappa: float, alpha: float,
                          warm: Optional[Dict[str, Any]]) -> Tuple[Dict[str, Any], float, float, np.ndarray]:
        """
        Solve the restricted master problem with subset of scenarios Ω.
        """
        raise NotImplementedError

    def eval_g(self, snapshot: Dict[str, Any]) -> np.ndarray:
        """
        Compute g(x, ξ) for a given solution snapshot.
        """
        raise NotImplementedError

    def report(self, snapshot: Dict[str, Any], eta: float, cvar: float, obj: float) -> Dict[str, Any]:
        """
        Build the results dictionary for logging and CSV output.
        """
        raise NotImplementedError

    def saa_solve(self, alpha: float) -> Dict[str, Any]:
        """
        Solve the Sample Average Approximation formulation.
        """
        raise NotImplementedError
    

# ===============================================================
# Definition of the four benchmark problems used in the paper.
# Each problem implements the BaseProblem interface:
#   - sample_random: generates scenarios
#   - deterministic_avg: solves the deterministic average approximation
#   - SolveMaster: solves the CVaR master problem (used in M1–M4)
#   - eval_g: evaluates g(x, ξ)
#   - report: formats results for CSV output
#   - saa_solve: Sample Average Approximation formulation (M5)
# ===============================================================

# ==========================
# Problem 1
# ==========================

class Problem1(BaseProblem):
    name = "prob1"

    def sample_random(self, seed: int, ne: int):
        np.random.seed(seed)
        self.ne = ne
        self.lambda_1 = np.random.normal( 1.0, 0.20, ne)
        self.lambda_2 = np.random.normal(-2.0, 0.10, ne)

    def g_eval(self, x1: float, x2: float) -> np.ndarray:
        return self.lambda_1*x1 + (self.lambda_2+3.0)*x2 - 5.0

    def deterministic_avg(self) -> Dict[str, Any]:
        m = ConcreteModel()
        m.x1 = Var(bounds=(-10, 10))
        m.x2 = Var(bounds=(-10, 10))
        m.obj = Objective(expr=-(m.x1 + m.x2), sense=minimize)
        m.con = Constraint(expr=self.lambda_1.mean()*m.x1 + (self.lambda_2.mean() + 3)*m.x2 - 5 <= 0)
        gurobi_solve(m)
        return {"x1": float(value(m.x1)), "x2": float(value(m.x2))}

    def SolveMaster(self, Omega, kappa, alpha, warm):
        S = self.ne
        inv = 1.0/(1.0 - alpha); pj = 1.0/S

        Omega_set = set(Omega)
        is_full = (len(Omega_set) == S and Omega_set == set(range(S)))
        O = range(S) if is_full else sorted(Omega_set)

        m = ConcreteModel()
        m.S = O

        if warm is None:
            m.x1 = Var(bounds=(-10, 10))
            m.x2 = Var(bounds=(-10, 10))
        else:
            m.x1 = Var(bounds=(-10, 10), initialize=float(warm.get("x1", 0.0)))
            m.x2 = Var(bounds=(-10, 10), initialize=float(warm.get("x2", 0.0)))

        m.eta= Var(domain=Reals)
        m.v  = Var(m.S, domain=NonNegativeReals)
        m.obj= Objective(expr=-(m.x1 + m.x2), sense=minimize)
        m.viol = Constraint(m.S, rule=lambda mm, j:
            mm.v[j] >= self.lambda_1[j]*mm.x1 + (self.lambda_2[j]+3)*mm.x2 - 5 - mm.eta)
        m.cvar = Constraint(expr=m.eta + inv*pj*sum(m.v[j] for j in m.S) <= kappa)
        gurobi_solve(m)
        snapshot = {"x1": float(value(m.x1)), "x2": float(value(m.x2))}
        gvec = self.g_eval(snapshot["x1"], snapshot["x2"])
        return snapshot, float(value(m.eta)), float(value(m.obj)), gvec

    def eval_g(self, snapshot: Dict[str, Any]) -> np.ndarray:
        return self.g_eval(snapshot["x1"], snapshot["x2"])

    def report(self, snapshot: Dict[str, Any], eta: float, cvar: float, obj: float) -> Dict[str, Any]:
        return {"fobj": -(snapshot["x1"] + snapshot["x2"]),
                "x1": snapshot["x1"], "x2": snapshot["x2"]}

    def saa_solve(self, alpha: float) -> Dict[str, Any]:
        S = self.ne
        lam1, lam2 = self.lambda_1, self.lambda_2
        X1_MAX = X2_MAX = 20.0
        bigM = max(0.0, float(np.max(lam1*X1_MAX + (lam2+3.0)*X2_MAX - 5.0)))
        m = ConcreteModel()
        m.x1  = Var()
        m.x2  = Var()
        m.eta = Var()
        m.yi  = Var(range(S), domain=Binary)
        m.obj = Objective(expr=-(m.x1 + m.x2), sense=minimize)
        m.cons = Constraint(range(S), rule=lambda mm,j:
            lam1[j]*mm.x1 + (lam2[j]+3)*mm.x2 - 5 - mm.eta <= bigM*(1 - mm.yi[j]))
        m.prob = Constraint(expr=sum(m.yi[j] for j in range(S))/S >= alpha)
        m.etanonpos = Constraint(expr=m.eta <= 0)
        gurobi_solve(m)
        x1_opt = float(value(m.x1)); x2_opt = float(value(m.x2)); eta_opt = float(value(m.eta))
        fobj   = float(value(m.obj))
        g_vals = lam1*x1_opt + (lam2+3.0)*x2_opt - 5.0
        z_vals = np.maximum(0.0, g_vals - eta_opt)
        cvar   = eta_opt + z_vals.mean()/(1-alpha)
        return {"fobj": fobj, "x1": x1_opt, "x2": x2_opt, "VaR": eta_opt, "CVaR": cvar}


# ==========================
# Problem 2
# ==========================

class Problem2(BaseProblem):
    name = "prob2"

    def sample_random(self, seed: int, ne: int):
        np.random.seed(seed)
        self.ne = ne
        self.lambda_1 = np.random.normal( 1.0, 0.20, ne)
        self.lambda_2 = np.random.normal(-2.0, 0.10, ne)

    def g_eval(self, x1: float, x2: float) -> np.ndarray:
        return x2 - self.lambda_1*(x1**2) - self.lambda_2

    def deterministic_avg(self) -> Dict[str, Any]:
        m = ConcreteModel()
        m.x1 = Var(bounds=(0.5, 5))
        m.x2 = Var(bounds=(-5, 5))
        m.obj= Objective(expr=m.x1**2 + m.x2**2, sense=minimize)
        m.con= Constraint(expr=m.x2 - float(self.lambda_1.mean())*(m.x1**2) - float(self.lambda_2.mean()) <= 0)
        ipopt_solve(m)
        return {"x1": float(value(m.x1)), "x2": float(value(m.x2))}

    def SolveMaster(self, Omega, kappa, alpha, warm):
        S = self.ne
        inv = 1.0/(1.0 - alpha); pj = 1.0/S
        Omega_set = set(Omega)
        is_full = (len(Omega_set) == S and Omega_set == set(range(S)))
        O = range(S) if is_full else sorted(Omega_set)

        m = ConcreteModel()
        m.S = O

        if warm is None:
            m.x1 = Var(bounds=(0.5, 5))
            m.x2 = Var(bounds=(-5, 5))
        else:
            m.x1 = Var(bounds=(0.5, 5), initialize=float(warm.get("x1", 1.0)))
            m.x2 = Var(bounds=(-5, 5),  initialize=float(warm.get("x2", 0.0)))

        m.eta= Var(domain=Reals)
        m.v  = Var(m.S, domain=NonNegativeReals)
        m.obj= Objective(expr=m.x1**2 + m.x2**2, sense=minimize)
        m.viol=Constraint(m.S, rule=lambda mm, j:
            mm.v[j] >= mm.x2 - self.lambda_1[j]*(mm.x1**2) - self.lambda_2[j] - mm.eta)
        m.cvar=Constraint(expr=m.eta + inv*pj*sum(m.v[j] for j in m.S) <= kappa)
        ipopt_solve(m)
        snapshot = {"x1": float(value(m.x1)), "x2": float(value(m.x2))}
        gvals = self.g_eval(snapshot["x1"], snapshot["x2"])
        return snapshot, float(value(m.eta)), float(value(m.obj)), gvals

    def eval_g(self, snapshot: Dict[str, Any]) -> np.ndarray:
        return self.g_eval(snapshot["x1"], snapshot["x2"])

    def report(self, snapshot: Dict[str, Any], eta: float, cvar: float, obj: float) -> Dict[str, Any]:
        return {"fobj": snapshot["x1"]**2 + snapshot["x2"]**2,
                "x1": snapshot["x1"], "x2": snapshot["x2"]}

    def saa_solve(self, alpha: float) -> Dict[str, Any]:
        ne = self.ne
        lam1, lam2 = self.lambda_1, self.lambda_2
        bigM = 20.0
        m = ConcreteModel()
        m.x1  = Var()
        m.x2  = Var()
        m.eta = Var()
        m.yi  = Var(range(ne), domain=Binary)
        m.obj = Objective(expr=m.x1**2 + m.x2**2, sense=minimize)
        m.cons = Constraint(range(ne), rule=lambda mm,j:
            mm.x2 - lam1[j]*(mm.x1**2) - lam2[j] - mm.eta <= bigM*(1 - mm.yi[j]))
        m.prob = Constraint(expr=sum(m.yi[j] for j in range(ne))/ne >= alpha)
        m.etanonpos = Constraint(expr=m.eta <= 0)
        gurobi_solve(m)
        x1_opt = float(value(m.x1)); x2_opt = float(value(m.x2)); eta_opt = float(value(m.eta))
        fobj   = float(value(m.obj))
        g_vals = x2_opt - lam1*(x1_opt**2) - lam2
        z_vals = np.maximum(0.0, g_vals - eta_opt)
        cvar   = eta_opt + z_vals.mean()/(1-alpha)
        return {"fobj": fobj, "x1": x1_opt, "x2": x2_opt, "VaR": eta_opt, "CVaR": cvar}


# ==========================
# Problem 3
# ==========================

class Problem3(BaseProblem):
    name = "prob3"

    def sample_random(self, seed: int, ne: int):
        np.random.seed(seed)
        self.ne = ne
        self.w1 = np.random.uniform(low=1.0,   high=4.0,  size=ne)
        self.w2 = np.random.uniform(low=1/3.0, high=1.0,  size=ne)

    def g_eval(self, x1: float, x2: float) -> np.ndarray:
        return np.maximum(7.0 - self.w1*x1 - x2, 4.0 - self.w2*x1 - x2)

    def deterministic_avg(self) -> Dict[str, Any]:
        w1_bar = float(self.w1.mean()); w2_bar = float(self.w2.mean())
        m = ConcreteModel()
        m.x1 = Var(domain=NonNegativeReals)
        m.x2 = Var(domain=NonNegativeReals)
        m.obj= Objective(expr=m.x1 + m.x2, sense=minimize)
        m.con1= Constraint(expr=7.0 - w1_bar*m.x1 - m.x2 <= 0)
        m.con2= Constraint(expr=4.0 - w2_bar*m.x1 - m.x2 <= 0)
        gurobi_solve(m)
        return {"x1": float(value(m.x1)), "x2": float(value(m.x2))}

    def SolveMaster(self, Omega, kappa, alpha, warm):
        S = self.ne
        inv = 1.0/(1.0 - alpha); pj = 1.0/S
        Omega_set = set(Omega)
        is_full = (len(Omega_set) == S and Omega_set == set(range(S)))
        O = range(S) if is_full else sorted(Omega_set)

        m = ConcreteModel()
        m.S = O

        if warm is None:
            m.x1 = Var(domain=NonNegativeReals)
            m.x2 = Var(domain=NonNegativeReals)
        else:
            m.x1 = Var(domain=NonNegativeReals, initialize=float(warm.get("x1", 0.0)))
            m.x2 = Var(domain=NonNegativeReals, initialize=float(warm.get("x2", 0.0)))

        m.eta= Var(domain=Reals)
        m.v  = Var(m.S, domain=NonNegativeReals)
        m.obj= Objective(expr=m.x1 + m.x2, sense=minimize)
        m.vcon1 = Constraint(m.S, rule=lambda mm,j: mm.v[j] >= 7.0 - self.w1[j]*mm.x1 - mm.x2 - mm.eta)
        m.vcon2 = Constraint(m.S, rule=lambda mm,j: mm.v[j] >= 4.0 - self.w2[j]*mm.x1 - mm.x2 - mm.eta)
        m.cvar  = Constraint(expr=m.eta + inv*pj*sum(m.v[j] for j in m.S) <= kappa)
        gurobi_solve(m)
        snapshot = {"x1": float(value(m.x1)), "x2": float(value(m.x2))}
        gvec = self.g_eval(snapshot["x1"], snapshot["x2"])
        return snapshot, float(value(m.eta)), float(value(m.obj)), gvec

    def eval_g(self, snapshot: Dict[str, Any]) -> np.ndarray:
        return self.g_eval(snapshot["x1"], snapshot["x2"])

    def report(self, snapshot: Dict[str, Any], eta: float, cvar: float, obj: float) -> Dict[str, Any]:
        return {"fobj": snapshot["x1"] + snapshot["x2"],
                "x1": snapshot["x1"], "x2": snapshot["x2"]}

    def saa_solve(self, alpha: float) -> Dict[str, Any]:
        S = self.ne
        w1, w2 = self.w1, self.w2
        bigM = 7.0
        m = ConcreteModel()
        m.x1  = Var(domain=NonNegativeReals)
        m.x2  = Var(domain=NonNegativeReals)
        m.eta = Var()
        m.g   = Var(range(S))
        m.y   = Var(range(S), domain=Binary)
        m.obj = Objective(expr=m.x1 + m.x2, sense=minimize)
        m.gA  = Constraint(range(S), rule=lambda mm,j: mm.g[j] >= 7.0 - w1[j]*mm.x1 - mm.x2)
        m.gB  = Constraint(range(S), rule=lambda mm,j: mm.g[j] >= 4.0 - w2[j]*mm.x1 - mm.x2)
        m.gM  = Constraint(range(S), rule=lambda mm,j: mm.g[j] - mm.eta <= bigM*(1 - mm.y[j]))
        m.eta_nonpos = Constraint(expr=m.eta <= 0)
        m.prob = Constraint(expr=sum(m.y[j] for j in range(S)) >= alpha*S)
        gurobi_solve(m)
        x1_opt = float(value(m.x1)); x2_opt = float(value(m.x2)); eta_opt = float(value(m.eta))
        fobj   = float(value(m.obj))
        g_vals = np.maximum(7.0 - w1*x1_opt - x2_opt, 4.0 - w2*x1_opt - x2_opt)
        z_vals = np.maximum(g_vals - eta_opt, 0.0)
        cvar   = eta_opt + z_vals.mean()/(1-alpha)
        return {"fobj": fobj, "x1": x1_opt, "x2": x2_opt, "VaR": eta_opt, "CVaR": cvar}


# ==========================
# Problem 4
# ==========================

class Problem4(BaseProblem):
    name = "prob4"
    # Parameters
    T = 32
    dt = 15*60.0
    mu1, mu2 = 15.0, 12.0
    sigma1, sigma2 = 0.375, 0.24
    rho1, rho2 = 0.5, 0.5
    l1_max, l1_min = 95_000.0, 0.0
    l2_max, l2_min = 11_000.0, 0.0
    l1_0,  l2_0    = 120.0, 130.0
    m1, m2, m3     = 55.0, 65.0, 80.0
    w1, w2         = 20.0, 15.0
    eff1, eff2, eff3 = 0.638, 0.741, 0.694
    pi = np.array([
        2.5,2.5,3.75,6.25,5.0,3.75,2.5,2.5,2.5,2.5,2.5,2.5,
        2.5,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.5,2.5,2.5,2.5,
        5.0,5.0,6.25,7.5,6.25,5.0,3.75,2.5
    ])

    def _chol_bidiag(self, T, sig, rho):
        C = np.zeros((T, T)); np.fill_diagonal(C, sig**2)
        for t in range(T-1):
            C[t, t+1] = C[t+1, t] = rho * sig**2
        return np.linalg.cholesky(C)

    def sample_random(self, seed: int, ne: int):
        np.random.seed(seed)
        self.S = ne
        L1 = self._chol_bidiag(self.T, self.sigma1, self.rho1)
        L2 = self._chol_bidiag(self.T, self.sigma2, self.rho2)
        self.infl1 = self.mu1 + np.random.randn(ne, self.T) @ L1.T
        self.infl2 = self.mu2 + np.random.randn(ne, self.T) @ L2.T
        c1 = self.w1 - self.w2 - self.eff1*self.pi
        c2 = self.w1 - self.w2 - self.eff2*self.pi
        c3 = self.w2 - self.eff3*self.pi
        self.c = (c1, c2, c3)

    def compute_scenario_violations(self, x1: np.ndarray, x2: np.ndarray, x3: np.ndarray) -> np.ndarray:
        S, T = self.S, self.T
        g = np.zeros(S)
        for j in range(S):
            worst = -1e15
            lv1 = self.l1_0; lv2 = self.l2_0
            for t in range(T):
                lv1 += self.dt*(self.infl1[j,t] - (x1[t] + x2[t]))
                lv2 += self.dt*(self.infl2[j,t] +  x1[t] + x2[t] - x3[t])
                v0 = lv1 - self.l1_max
                v1 = self.l1_min - lv1
                v2 = lv2 - self.l2_max
                v3 = self.l2_min - lv2
                worst = max(worst, v0, v1, v2, v3)
            g[j] = worst
        return g

    def deterministic_avg(self) -> Dict[str, Any]:
        T = self.T; c1, c2, c3 = self.c
        m = ConcreteModel(); m.T = range(T)
        m.x1=Var(m.T, bounds=(0, self.m1))
        m.x2=Var(m.T, bounds=(0, self.m2))
        m.x3=Var(m.T, bounds=(0, self.m3))
        m.obj=Objective(expr=sum(c1[t]*m.x1[t]+c2[t]*m.x2[t]+c3[t]*m.x3[t] for t in m.T), sense=minimize)
        def l1_up(mm,t):
            lvl = self.l1_0 + self.dt*sum(self.infl1.mean(0)[τ] - (mm.x1[τ]+mm.x2[τ]) for τ in range(t+1))
            return lvl <= self.l1_max
        def l2_up(mm,t):
            lvl = self.l2_0 + self.dt*sum(self.infl2.mean(0)[τ] + (mm.x1[τ]+mm.x2[τ]-mm.x3[τ]) for τ in range(t+1))
            return lvl <= self.l2_max
        m.c1=Constraint(m.T, rule=l1_up); m.c2=Constraint(m.T, rule=l2_up)
        gurobi_solve(m)
        snap = {"x1": np.array([float(value(m.x1[t])) for t in m.T]),
                "x2": np.array([float(value(m.x2[t])) for t in m.T]),
                "x3": np.array([float(value(m.x3[t])) for t in m.T])}
        return snap

    def SolveMaster(self, Omega, kappa, alpha, warm):
        S = self.S
        inv = 1.0/(1.0 - alpha); pj = 1.0/S
        c1, c2, c3 = self.c
        T = self.T

        Omega_set = set(Omega)
        is_full = (len(Omega_set) == S and Omega_set == set(range(S)))
        O = range(S) if is_full else sorted(Omega_set)

        m = ConcreteModel(); m.T = range(T); m.S = O

        if warm is None:
            m.x1=Var(m.T, bounds=(0, self.m1))
            m.x2=Var(m.T, bounds=(0, self.m2))
            m.x3=Var(m.T, bounds=(0, self.m3))
        else:
            m.x1=Var(m.T, bounds=(0, self.m1), initialize={t: float(warm["x1"][t]) for t in m.T})
            m.x2=Var(m.T, bounds=(0, self.m2), initialize={t: float(warm["x2"][t]) for t in m.T})
            m.x3=Var(m.T, bounds=(0, self.m3), initialize={t: float(warm["x3"][t]) for t in m.T})

        m.eta=Var(domain=Reals); m.v=Var(m.S, domain=NonNegativeReals)
        m.obj=Objective(expr=sum(c1[t]*m.x1[t]+c2[t]*m.x2[t]+c3[t]*m.x3[t] for t in m.T), sense=minimize)

        def viol(mm, j, t, k):
            lv1 = self.l1_0 + self.dt*sum(self.infl1[j,τ] - (mm.x1[τ]+mm.x2[τ]) for τ in range(t+1))
            lv2 = self.l2_0 + self.dt*sum(self.infl2[j,τ] + (mm.x1[τ]+mm.x2[τ]-mm.x3[τ]) for τ in range(t+1))
            expr = [lv1 - self.l1_max, self.l1_min - lv1, lv2 - self.l2_max, self.l2_min - lv2][k]
            return mm.v[j] >= expr - mm.eta
        m.viol = Constraint([(j,t,k) for j in m.S for t in m.T for k in range(4)], rule=viol)
        m.cvar = Constraint(expr=m.eta + inv*pj*sum(m.v[j] for j in m.S) <= kappa)
        gurobi_solve(m)
        snapshot = {"x1": np.array([float(value(m.x1[t])) for t in m.T]),
                    "x2": np.array([float(value(m.x2[t])) for t in m.T]),
                    "x3": np.array([float(value(m.x3[t])) for t in m.T])}
        gvec = self.compute_scenario_violations(snapshot["x1"], snapshot["x2"], snapshot["x3"])
        return snapshot, float(value(m.eta)), float(value(m.obj)), gvec

    def eval_g(self, snapshot: Dict[str, Any]) -> np.ndarray:
        return self.compute_scenario_violations(snapshot["x1"], snapshot["x2"], snapshot["x3"])

    def report(self, snapshot: Dict[str, Any], eta: float, cvar: float, obj: float) -> Dict[str, Any]:
        return {"fobj": obj, "x1": "", "x2": ""}

    def saa_solve(self, alpha: float) -> Dict[str, Any]:
        S, T = self.S, self.T
        c1, c2, c3 = self.c
        bigM = 25_000

        m = ConcreteModel()
        m.Tset = range(T)
        m.Sset = range(S)
        m.x1  = Var(m.Tset, domain=NonNegativeReals)
        m.x2  = Var(m.Tset, domain=NonNegativeReals)
        m.x3  = Var(m.Tset, domain=NonNegativeReals)
        m.eta = Var()
        m.g   = Var(m.Sset, domain=NonNegativeReals)
        m.y   = Var(m.Sset, domain=Binary)

        m.obj = Objective(expr=sum(c1[t]*m.x1[t] + c2[t]*m.x2[t] + c3[t]*m.x3[t] for t in m.Tset), sense=minimize)

        def reservoir_violation(mm, j, t, k):
            lv1 = self.l1_0 + self.dt*sum(self.infl1[j, tau] - (mm.x1[tau] + mm.x2[tau]) for tau in range(t+1))
            lv2 = self.l2_0 + self.dt*sum(self.infl2[j, tau] + (mm.x1[tau] + mm.x2[tau] - mm.x3[tau]) for tau in range(t+1))
            if   k == 0: return mm.g[j] >= lv1 - self.l1_max
            elif k == 1: return mm.g[j] >= self.l1_min - lv1
            elif k == 2: return mm.g[j] >= lv2 - self.l2_max
            else:        return mm.g[j] >= self.l2_min - lv2

        m.reservoir_violation = Constraint([(j,t,k) for j in m.Sset for t in m.Tset for k in range(4)], rule=reservoir_violation)
        m.x1cap = Constraint(m.Tset, rule=lambda mm, t: mm.x1[t] <= self.m1)
        m.x2cap = Constraint(m.Tset, rule=lambda mm, t: mm.x2[t] <= self.m2)
        m.x3cap = Constraint(m.Tset, rule=lambda mm, t: mm.x3[t] <= self.m3)

        m.gMinusEta  = Constraint(m.Sset, rule=lambda mm, j: mm.g[j] - mm.eta <= bigM*(1 - mm.y[j]))
        m.eta_nonpos = Constraint(expr=m.eta <= 0)
        m.prob       = Constraint(expr=sum(m.y[j] for j in m.Sset) >= alpha*S)

        gurobi_solve(m)

        fobj    = float(value(m.obj))
        eta_opt = float(value(m.eta))
        x1_sol  = np.array([float(value(m.x1[t])) for t in m.Tset])
        x2_sol  = np.array([float(value(m.x2[t])) for t in m.Tset])
        x3_sol  = np.array([float(value(m.x3[t])) for t in m.Tset])

        g_vals   = self.compute_scenario_violations(x1_sol, x2_sol, x3_sol)
        cvar_opt = eta_opt + np.mean(np.maximum(0.0, g_vals - eta_opt)) / (1.0 - alpha)

        return {"fobj": fobj, "VaR": eta_opt, "CVaR": cvar_opt}

# ==========================
# CSV HEADER
# ==========================
# The COMMON_HEADER tuple defines the column names that will be written
# into the output CSV file for every experiment. Each row in the results
# corresponds to a single run of a given method on a selected problem,
# with a specific seed, probability level (pf0), and number of scenarios (ne).

COMMON_HEADER = (
    "method","problem","seed","pf0","ne",
    "fobj","x1","x2","VaR","CVaR","slope","iters","time_s"
)

@dataclass
class ExperimentConfig:
    seeds: List[int]
    pf_vals: List[float]
    ne_vals: List[int]
    csv_path: str = "RESULTS_ALLs.csv"


# =============================================================================
# This part implements the five solution methodologies used in the paper
#
# Methodology:
# 1. UnitSlopeCVaRCC             -> Methodology 1: Unit-Slope
# 2. SecantCVaRCC                -> Methodology 2: Secant 
# 3. OuterRootFinding_UnitSlope  -> Methodology 3: Unit-Slope-AS
# 4. OuterRootFinding_Secant     -> Methodology 4: Secant-AS
# 5. methodology_5_saa           -> Methodology 5: Sample Average Approximation 
#
# =============================================================================

# ==========================
# Methodology 1: Unit-Slope
# ==========================

def UnitSlopeCVaRCC(problem: BaseProblem, pf0: float) -> Dict[str, Any]:
    eps = 1e-6
    max_iter = 50
    kappa = 0.0
    warm = None  
    slope = float('nan')
    hist: List[Tuple[float,float]] = []

    Omega_all = _all_indices(problem)
    n_all = len(list(Omega_all))
    varlp = VarCvarLPCache(n_all, pf0)

    for k in range(1, max_iter+1):
        Omega_all = _all_indices(problem) 
        snapshot, eta_mod, obj, g_all = problem.SolveMaster(Omega_all, kappa, pf0, warm)
        eta_opt, cvar_val = varlp.solve(np.asarray(g_all))

        hist.append((kappa, eta_opt))
        if len(hist) >= 2 and abs(hist[-1][0]-hist[-2][0]) > 1e-12:
            slope = (hist[-1][1]-hist[-2][1])/(hist[-1][0]-hist[-2][0])

        if abs(eta_opt) <= eps:
            rep = problem.report(snapshot, eta_opt, cvar_val, obj)
            rep.update({"VaR": eta_opt, "CVaR": cvar_val, "slope": slope, "iters": k})
            return rep

        kappa -= eta_opt
        warm = snapshot

    rep = problem.report(snapshot, eta_opt, cvar_val, obj)
    rep.update({"VaR": eta_opt, "CVaR": cvar_val, "slope": slope, "iters": max_iter})
    return rep


# ==========================
# Methodology 2: Secant
# ==========================

def SecantCVaRCC(problem: BaseProblem, pf0: float) -> Dict[str, Any]:
    eps = 1e-6
    max_iter = 50
    phi = (1.0 + 5.0**0.5) / 2.0

    warm = None 
    Omega_all = _all_indices(problem)
    n_all = len(list(Omega_all))
    varlp = VarCvarLPCache(n_all, pf0)   

    k_prev = 0.0
    snap_prev, _, obj_prev, g_prev = problem.SolveMaster(Omega_all, k_prev, pf0, warm)
    eta_prev, cvar_prev = varlp.solve(np.asarray(g_prev))
    
    # Different initialization rules for k_curr can be tested here.
    k_curr = -phi * eta_prev
    # k_curr = -eta_prev
    # k_curr = -eta_prev/2
    # etc.
    snap_curr, _, obj_curr, g_curr = problem.SolveMaster(Omega_all, k_curr, pf0, snap_prev)
    eta_curr, cvar_curr = varlp.solve(np.asarray(g_curr))

    slope = float('nan')

    for k in range(1, max_iter+1):
        denom = (k_curr - k_prev)
        slope = (eta_curr - eta_prev) / denom if abs(denom) > 1e-12 else float('nan')

        if abs(eta_curr) <= eps:
            rep = problem.report(snap_curr, eta_curr, cvar_curr, obj_curr)
            rep.update({"VaR": eta_curr, "CVaR": cvar_curr, "slope": slope, "iters": k})
            return rep

        k_next = (k_curr - eta_curr/slope) if (isinstance(slope, float) and abs(slope) > 1e-12) else k_curr
        snap_next, _, obj_next, g_next = problem.SolveMaster(Omega_all, k_next, pf0, snap_curr)
        eta_next, cvar_next = varlp.solve(np.asarray(g_next))

        k_prev, eta_prev = k_curr, eta_curr
        k_curr, eta_curr = k_next, eta_next
        obj_curr, cvar_curr = obj_next, cvar_next
        snap_curr = snap_next

    rep = problem.report(snap_curr, eta_curr, cvar_curr, obj_curr)
    rep.update({"VaR": eta_curr, "CVaR": cvar_curr, "slope": slope, "iters": max_iter})
    return rep

# ========================================================
# ActiveSetInnerLoop: Active-Set Inner Loop for Fixed 𝜅
# ========================================================

def ActiveSetInnerLoop(problem: BaseProblem, alpha: float, kappa: float,
                               Omega_init: Iterable[int], warm_init: Dict[str, Any],
                               eps: float, max_inner: int) -> Tuple[Dict[str, Any], float, float, set, int, np.ndarray, float]:
    Omega = set(Omega_init)
    warm  = dict(warm_init)
    it = 0
    while True:
        it += 1
        snapshot, eta_k, obj_k, gvals = problem.SolveMaster(Omega, kappa, alpha, warm)
        eta_check, cvar_check = VarCvarLPCache(len(gvals), alpha).solve(gvals)
        new_idx = set(np.where(gvals >= eta_check - eps)[0])
        prev_len = len(Omega)
        Omega.update(new_idx)
        warm = snapshot
        if len(Omega) == prev_len or it >= max_inner:
            return snapshot, eta_check, obj_k, Omega, it, gvals, cvar_check


# ==============================
# Methodology 3: Unit-Slope-AS
# ==============================

def OuterRootFinding_UnitSlope(problem: BaseProblem, pf0: float) -> Dict[str, Any]:
    eps = 1e-6
    warm = problem.deterministic_avg()
    g0 = problem.eval_g(warm)
    eta0, _ = VarCvarLPCache(len(g0), pf0).solve(g0)
    Omega = set(np.where(g0 >= eta0 - eps)[0])

    max_k = 50
    max_inner = 50
    eta_hist: List[float] = []
    kappa_hist: List[float] = [0.0]
    slope = float('nan')

    for k in range(1, max_k+1):
        kappa_try = -sum(eta_hist)
        warm, eta_k, obj_k, Omega, inner_it, g_vec, CVaR = ActiveSetInnerLoop(
            problem, pf0, kappa_try, Omega, warm, eps, max_inner
        )
        eta_hist.append(eta_k); kappa_hist.append(kappa_try)
        if k >= 2 and abs(kappa_hist[-1]-kappa_hist[-2]) > 1e-12:
            slope = (eta_hist[-1]-eta_hist[-2])/(kappa_hist[-1]-kappa_hist[-2])
        if abs(eta_k) <= eps:
            break

    rep = problem.report(warm, eta_k, CVaR, obj_k)
    rep.update({"VaR": eta_k, "CVaR": CVaR, "slope": slope, "iters": k})
    return rep

# ==============================
# Methodology 4: Secant-AS
# ==============================

def OuterRootFinding_Secant(problem: BaseProblem, pf0: float) -> Dict[str, Any]:
    eps = 1e-6
    eps_div = 1e-12
    phi = (1.0 + 5.0**0.5) / 2.0
    max_k = 50
    max_inner = 50

    warm = problem.deterministic_avg()
    g0 = problem.eval_g(warm)
    eta0, _ = VarCvarLPCache(len(g0), pf0).solve(g0)
    Omega = set(np.where(g0 >= eta0 - eps)[0])

    k_prev = 0.0
    warm, eta_prev, _, Omega, _, _, _ = ActiveSetInnerLoop(
        problem, pf0, k_prev, Omega, warm, eps, max_inner
    )

    # Different initialization rules for k_curr can be tested here.
    k_curr = -phi * eta_prev
    # k_curr = -eta_prev
    # k_curr = -eta_prev/2
    # etc.

    warm, eta_curr, obj_curr, Omega, _, _, CVaR_curr = ActiveSetInnerLoop(
        problem, pf0, k_curr, Omega, warm, eps, max_inner
    )

    slope = float('nan')
    for k in range(1, max_k+1):
        if abs(k_curr - k_prev) > eps_div:
            slope = (eta_curr - eta_prev)/(k_curr - k_prev)
        else:
            slope = float('nan')

        if abs(eta_curr) <= eps:
            break

        k_next = (k_curr - eta_curr/slope) if (isinstance(slope, float) and abs(slope) > eps_div) else k_curr
        k_prev, eta_prev = k_curr, eta_curr
        k_curr = k_next
        warm, eta_curr, obj_curr, Omega, _, _, CVaR_curr = ActiveSetInnerLoop(
            problem, pf0, k_curr, Omega, warm, eps, max_inner
        )

    rep = problem.report(warm, eta_curr, CVaR_curr, obj_curr)
    rep.update({"VaR": eta_curr, "CVaR": CVaR_curr, "slope": slope, "iters": k})
    return rep


# =============================================
# Methodology 5: Sample Average Approximation 
# =============================================

def methodology_5_saa(problem: BaseProblem, pf0: float) -> Dict[str, Any]:
    res = problem.saa_solve(alpha=pf0)
    out = {
        "fobj": res.get("fobj",""),
        "x1":   res.get("x1",""),
        "x2":   res.get("x2",""),
        "VaR":  res.get("VaR",""),
        "CVaR": res.get("CVaR",""),
        "slope": float('nan'),
        "iters": 1
    }
    return out

# ===========================================================================================================
# ExperimentRunner: This class manages the execution of experiments for a given problem and configuration. 
# ===========================================================================================================

class ExperimentRunner:
    def __init__(self, problem: BaseProblem, cfg: ExperimentConfig):
        self.problem = problem
        self.cfg = cfg

    def _ensure_header(self, path: pathlib.Path):
        if not path.exists():
            with path.open("w", newline="") as f:
                csv.writer(f).writerow(COMMON_HEADER)

    def solve_instance(self, method: int, seed: int, pf0: float, ne: int) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self.problem.sample_random(seed, ne)

        if   method == 1: out = UnitSlopeCVaRCC(self.problem, pf0)
        elif method == 2: out = SecantCVaRCC(self.problem, pf0)
        elif method == 3: out = OuterRootFinding_UnitSlope(self.problem, pf0)
        elif method == 4: out = OuterRootFinding_Secant(self.problem, pf0)
        elif method == 5: out = methodology_5_saa(self.problem, pf0)
        else:
            raise ValueError("Unknown method. Use 1, 2, 3, 4 or 5.")

        out["time_s"] = time.perf_counter() - t0
        return out

    def run(self, method: int):
        csv_path = pathlib.Path(self.cfg.csv_path)
        self._ensure_header(csv_path)
        for pf in self.cfg.pf_vals:
            for sd in self.cfg.seeds:
                for ne in self.cfg.ne_vals:
                    print(f"→ method={method}, problem={self.problem.name}, seed={sd}, pf0={pf}, ne={ne} …", end="", flush=True)
                    with contextlib.redirect_stdout(io.StringIO()):
                        rec = self.solve_instance(method, sd, pf, ne)

                    row = {
                        "method": method,
                        "problem": self.problem.name,
                        "seed": sd, "pf0": pf, "ne": ne,
                        "fobj": rec.get("fobj",""),
                        "x1": rec.get("x1",""),
                        "x2": rec.get("x2",""),
                        "VaR": rec.get("VaR",""),
                        "CVaR": rec.get("CVaR",""),
                        "slope": rec.get("slope",""),
                        "iters": rec.get("iters",""),
                        "time_s": rec.get("time_s",""),
                    }

                    with csv_path.open("a", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=COMMON_HEADER)
                        w.writerow(row)
                    print("ok")
        print(f"\nAccumulated results in: {csv_path.resolve()}\n")


# =======================================================================================
# Problem Factory: This function acts as a simple factory for creating problem instances.
# =======================================================================================

def make_problem(name: str) -> BaseProblem:
    name = name.lower()
    if name in ("1", "prob1"):  return Problem1()
    if name in ("2", "prob2"):  return Problem2()
    if name in ("3", "prob3"):  return Problem3()
    if name in ("4", "prob4"):  return Problem4()
    raise ValueError(f"Unknown problem: {name}")