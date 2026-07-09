# =================================================
# cvarcc_framework.py 
# Date: 18/08/25
# Authors: Pablo Diaz-Cachinero and Roberto Mínguez
# =================================================

from __future__ import annotations
from typing import Dict, Tuple, Any, Optional, Iterable
import numpy as np
from pyomo.environ import (
    ConcreteModel, Var, NonNegativeReals, Reals, Constraint, Binary, Param,
    Objective, minimize, value
)
import pyomo.environ as pyo
from scipy.optimize import minimize as scipy_minimize

from solvers import gurobi_solve, ipopt_solve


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
        inv = 1.0/(1.0 - alpha)
        pj = 1.0/S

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
        return snapshot, float(value(m.eta)), float(value(m.obj)), gvec, sum(1 for _ in m.component_data_objects(pyo.Var, active=True)), sum(1 for _ in m.component_data_objects(pyo.Constraint, active=True))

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
        x1_opt = float(value(m.x1)); x2_opt = float(value(m.x2))
        eta_opt = float(value(m.eta))
        fobj   = float(value(m.obj))
        g_vals = lam1*x1_opt + (lam2+3.0)*x2_opt - 5.0
        z_vals = np.maximum(0.0, g_vals - eta_opt)
        cvar   = eta_opt + z_vals.mean()/(1-alpha)

        cc_prob = sum(1 for j in range(S) if m.yi[j].value == 1) / S

        return {"fobj": fobj, "x1": x1_opt, "x2": x2_opt, "VaR": eta_opt, "CVaR": cvar, 
                # "memory": m,
                "nvars": sum(1 for _ in m.component_data_objects(Var, active=True)),
                "ncons": sum(1 for _ in m.component_data_objects(Constraint, active=True)),
                # "CC_prob": np.mean(g_vals <= 0),
                "CC_prob": cc_prob,
                "H": np.quantile(g_vals, alpha, method="inverted_cdf")}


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
        inv = 1.0/(1.0 - alpha)
        pj = 1.0/S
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
        return snapshot, float(value(m.eta)), float(value(m.obj)), gvals, sum(1 for _ in m.component_data_objects(pyo.Var, active=True)), sum(1 for _ in m.component_data_objects(pyo.Constraint, active=True))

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
        x1_opt = float(value(m.x1))
        x2_opt = float(value(m.x2))
        eta_opt = float(value(m.eta))
        fobj   = float(value(m.obj))
        g_vals = x2_opt - lam1*(x1_opt**2) - lam2
        z_vals = np.maximum(0.0, g_vals - eta_opt)
        cvar   = eta_opt + z_vals.mean()/(1-alpha)
        cc_prob = sum(1 for j in range(ne) if m.yi[j].value == 1) / ne

        return {"fobj": fobj, "x1": x1_opt, "x2": x2_opt, "VaR": eta_opt, "CVaR": cvar, 
                # "memory": m,
                "nvars": sum(1 for _ in m.component_data_objects(Var, active=True)),
                "ncons": sum(1 for _ in m.component_data_objects(Constraint, active=True)),
                # "CC_prob": np.mean(g_vals <= 0), 
                "CC_prob": cc_prob, 
                "H": np.quantile(g_vals, alpha, method="inverted_cdf")}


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
        w1_bar = float(self.w1.mean())
        w2_bar = float(self.w2.mean())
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
        inv = 1.0/(1.0 - alpha)
        pj = 1.0/S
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
        return snapshot, float(value(m.eta)), float(value(m.obj)), gvec, sum(1 for _ in m.component_data_objects(pyo.Var, active=True)), sum(1 for _ in m.component_data_objects(pyo.Constraint, active=True))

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
        x1_opt = float(value(m.x1))
        x2_opt = float(value(m.x2))
        eta_opt = float(value(m.eta))
        fobj   = float(value(m.obj))
        g_vals = np.maximum(7.0 - w1*x1_opt - x2_opt, 4.0 - w2*x1_opt - x2_opt)
        z_vals = np.maximum(g_vals - eta_opt, 0.0)
        cvar   = eta_opt + z_vals.mean()/(1-alpha)
        cc_prob = sum(1 for j in range(S) if m.y[j].value == 1) / S
        return {"fobj": fobj, "x1": x1_opt, "x2": x2_opt, "VaR": eta_opt, "CVaR": cvar, 
                # "memory": m,
                "nvars": sum(1 for _ in m.component_data_objects(Var, active=True)),
                "ncons": sum(1 for _ in m.component_data_objects(Constraint, active=True)),
                # "CC_prob": np.mean(g_vals <= 0), 
                "CC_prob": cc_prob, 
                "H": np.quantile(g_vals, alpha, method="inverted_cdf")}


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
        C = np.zeros((T, T))
        np.fill_diagonal(C, sig**2)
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
            lv1 = self.l1_0
            lv2 = self.l2_0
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
        T = self.T
        c1, c2, c3 = self.c
        m = ConcreteModel()
        m.T = range(T)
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
        m.c1=Constraint(m.T, rule=l1_up)
        m.c2=Constraint(m.T, rule=l2_up)
        gurobi_solve(m)
        snap = {"x1": np.array([float(value(m.x1[t])) for t in m.T]),
                "x2": np.array([float(value(m.x2[t])) for t in m.T]),
                "x3": np.array([float(value(m.x3[t])) for t in m.T])}
        return snap

    def SolveMaster(self, Omega, kappa, alpha, warm):
        S = self.S
        inv = 1.0/(1.0 - alpha)
        pj = 1.0/S
        c1, c2, c3 = self.c
        T = self.T

        Omega_set = set(Omega)
        is_full = (len(Omega_set) == S and Omega_set == set(range(S)))
        O = range(S) if is_full else sorted(Omega_set)

        m = ConcreteModel()
        m.T = range(T)
        m.S = O

        if warm is None:
            m.x1=Var(m.T, bounds=(0, self.m1))
            m.x2=Var(m.T, bounds=(0, self.m2))
            m.x3=Var(m.T, bounds=(0, self.m3))
        else:
            m.x1=Var(m.T, bounds=(0, self.m1), initialize={t: float(warm["x1"][t]) for t in m.T})
            m.x2=Var(m.T, bounds=(0, self.m2), initialize={t: float(warm["x2"][t]) for t in m.T})
            m.x3=Var(m.T, bounds=(0, self.m3), initialize={t: float(warm["x3"][t]) for t in m.T})

        m.eta=Var(domain=Reals)
        m.v=Var(m.S, domain=NonNegativeReals)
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
        return snapshot, float(value(m.eta)), float(value(m.obj)), gvec, sum(1 for _ in m.component_data_objects(pyo.Var, active=True)), sum(1 for _ in m.component_data_objects(pyo.Constraint, active=True))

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
            if   k == 0: 
                return mm.g[j] >= lv1 - self.l1_max
            elif k == 1: 
                return mm.g[j] >= self.l1_min - lv1
            elif k == 2: 
                return mm.g[j] >= lv2 - self.l2_max
            else:        
                return mm.g[j] >= self.l2_min - lv2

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
        cc_prob = sum(1 for j in range(S) if m.y[j].value == 1) / S

        return {"fobj": fobj, "VaR": eta_opt, "CVaR": cvar_opt, 
                # "memory": m,
                "nvars": sum(1 for _ in m.component_data_objects(Var, active=True)),
                "ncons": sum(1 for _ in m.component_data_objects(Constraint, active=True)),
                # "CC_prob": np.mean(g_vals <= 0), 
                "CC_prob": cc_prob, 
                "H": np.quantile(g_vals, alpha, method="inverted_cdf")}


class Problem5(BaseProblem):
    name = "prob5"

    # Parameters
    a = np.array([2., 2.], dtype=np.float64)
    Q = np.array([[5.5, 4.5],[4.5, 5.5]], dtype=np.float64)
    w = np.array([1., 1.], dtype=np.float64)
    
    def sample_random(self, seed: int, ne: int):
        np.random.seed(seed)
        self.ne = ne
        self.data = np.random.multivariate_normal([1.,1.], 20*np.eye(2), size = ne).astype(np.float64)
    
    def g_eval(self, x1: float, x2: float) -> np.ndarray:
        z1 = self.data[:, 0]
        z2 = self.data[:, 1]

        W11 = x1**2 - 2.5
        W22 = abs((x2 - 1.0))**3 + 0.2

        losses = (
            W11 * z1**2
            + W22 * z2**2
            + self.w[0] * z1
            + self.w[1] * z2
        )

        return losses

    def deterministic_avg(self) -> Dict[str, Any]:
        m = ConcreteModel()
        m.x1 = Var(bounds=(-10, 10))
        m.x2 = Var(bounds=(-10, 10))
        def obj_fun(mm):
            return 0.5 * ((mm.x1 - self.a[0])**2 * self.Q[0,0] + 2*(mm.x1 - self.a[0])*(mm.x2 - self.a[1])*self.Q[0,1] + (mm.x2 - self.a[1])**2 * self.Q[1,1])
        m.obj = Objective(
            rule=obj_fun,
            sense=minimize
        )
        def constraint_rule(mm):
            z1 = float(self.data[:, 0].mean())
            z2 = float(self.data[:, 1].mean())

            W11 = mm.x1**2 - 2.5
            W22 = abs((mm.x2 - 1.0))**3 + 0.2

            losses = (
                W11 * z1**2
                + W22 * z2**2
                + self.w[0] * z1
                + self.w[1] * z2
            )

            return losses <= 0
        m.con = Constraint(rule=constraint_rule)
        ipopt_solve(m)
        return {"x1": float(value(m.x1)), "x2": float(value(m.x2))}

    
    def SolveMaster_scipy(self, Omega, kappa, alpha, warm, disp=False):
        S = self.ne
        inv = 1.0 / (1.0 - alpha)
        pj = 1.0 / S

        Omega_set = set(Omega)
        is_full = (len(Omega_set) == S and Omega_set == set(range(S)))
        O = list(range(S)) if is_full else sorted(Omega_set)

        nO = len(O)
        # --------------------------------------------------
        # Variables:
        # y[0] = x1
        # y[1] = x2
        # y[2] = eta
        # y[3:] = v[j] para j en O
        # --------------------------------------------------

        def unpack(y):
            x1 = y[0]
            x2 = y[1]
            eta = y[2]
            v = y[3:]
            return x1, x2, eta, v

        def objective(y):
            x1, x2, eta, v = unpack(y)

            dx1 = x1 - self.a[0]
            dx2 = x2 - self.a[1]

            return 0.5 * (
                dx1**2 * self.Q[0, 0]
                + 2.0 * dx1 * dx2 * self.Q[0, 1]
                + dx2**2 * self.Q[1, 1]
            )

        def rhs_values(y):
            """
            Losses
            """
            x1, x2, eta, v = unpack(y)

            z1 = self.data[O, 0]
            z2 = self.data[O, 1]

            W11 = x1**2 + 0.5
            W22 = (x2 - 1.0)**3 + 0.2

            rhs = (
                W11 * z1**2
                + W22 * z2**2
                + self.w[0] * z1
                + self.w[1] * z2
            )

            return rhs

        def viol_constraints(y):
            """
            CVaR Constraint 1
            """
            x1, x2, eta, v = unpack(y)
            rhs = rhs_values(y)

            return v - rhs + eta

        def x2_constraint(y):
            """
            x2 - 1.0 >= 0
            """
            return y[1] - 1.0

        def cvar_constraint(y):
            """
            CVaR constraint
            """
            x1, x2, eta, v = unpack(y)
            return kappa - eta - inv * pj * np.sum(v)

        constraints = [
            {
                "type": "ineq",
                "fun": viol_constraints,
            },
            {
                "type": "ineq",
                "fun": x2_constraint,
            },
            {
                "type": "ineq",
                "fun": cvar_constraint,
            },
        ]

        # --------------------------------------------------
        # Bounds
        # --------------------------------------------------

        bounds = [
            (-10.0, 10.0),   # x1
            (-10.0, 10.0),   # x2
            (None, None),    # eta libre
        ]

        bounds += [(0.0, None)] * nO  # v[j] >= 0

        # --------------------------------------------------
        # Punto inicial
        # --------------------------------------------------

        if warm is None:
            x1_0 = 0.5
            x2_0 = 1.0
        else:
            x1_0 = float(warm.get("x1", 0.5))
            x2_0 = float(warm.get("x2", 1.0))
        # Need x2 >= 1.0
        x2_0 = max(x2_0, 1.0)

        rhs0_x = np.zeros(3 + nO)
        rhs0_x[0] = x1_0
        rhs0_x[1] = x2_0
        rhs0_x[2] = 0.0

        rhs0 = rhs_values(rhs0_x)

        # Una inicialización razonable:
        # eta_0 toma el máximo rhs para que v_0 pueda ser 0.
        # Después revisamos si CVaR <= kappa.
        eta_0 = float(np.max(rhs0))
        v_0 = np.maximum(rhs0 - eta_0, 0.0)

        y0 = np.concatenate([
            np.array([x1_0, x2_0, eta_0], dtype=float),
            v_0.astype(float),
        ])

        print("Initialize Optimization")
        res = scipy_minimize(
            objective,
            y0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={
                "ftol": 1e-9,
                "maxiter": 1000,
                "disp": disp,
            },
        )

        if not res.success:
            raise RuntimeError(f"SLSQP failed: {res.message}")

        x1_opt, x2_opt, eta_opt, v_opt = unpack(res.x)

        snapshot = {
            "x1": float(x1_opt),
            "x2": float(x2_opt),
        }

        gvec = self.g_eval(snapshot["x1"], snapshot["x2"])

        return (
            snapshot,
            float(eta_opt),
            float(res.fun),
            gvec,
            res.x.size,
            len(constraints) + nO
        )
    
    def SolveMaster(self, Omega, kappa, alpha, warm):
        S = self.ne
        inv = 1.0/(1.0 - alpha)
        pj = 1.0/S
        
        Omega_set = set(Omega)
        is_full = (len(Omega_set) == S and Omega_set == set(range(S)))
        O = range(S) if is_full else sorted(Omega_set)

        m = ConcreteModel()
        m.S = O

        if warm is None:
            m.x1 = Var(bounds=(-10, 10))
            m.x2 = Var(bounds=(-10, 10))
        else:
            m.x1 = Var(bounds=(-10, 10), initialize=float(warm.get("x1", 0.5)))
            m.x2 = Var(bounds=(-10, 10), initialize=float(warm.get("x2", 1.0)))
        

        # m.t2 = Var(domain=NonNegativeReals)
        # m.abs1 = Constraint(expr=m.t2 >= m.x2 - 1.0)
        # m.abs2 = Constraint(expr=m.t2 >= -(m.x2 - 1.0))
        m.eta = Var(domain=Reals)
        m.v = Var(m.S, domain=NonNegativeReals)

        def obj_fun(mm):
            return 0.5 * ((mm.x1 - self.a[0])**2 * self.Q[0,0] + 2*(mm.x1 - self.a[0])*(mm.x2 - self.a[1])*self.Q[0,1] + (mm.x2 - self.a[1])**2 * self.Q[1,1])
        m.obj = Objective(
            rule=obj_fun,
            sense=minimize
        )
        def constraint_rule(mm, j):
            z1 = float(self.data[j, 0])
            z2 = float(self.data[j, 1])

            W11 = mm.x1**2 - 2.5
            # W22 = abs((mm.x2 - 1.0))**3 + 0.2
            W22 = (mm.x2 - 1)**3 + 0.2

            rhs = (
                W11 * z1**2
                + W22 * z2**2
                + self.w[0] * z1
                + self.w[1] * z2
            )

            return mm.v[j] >= rhs - mm.eta
        m.viol = Constraint(m.S, rule=constraint_rule)
        m.absx2 = Constraint(expr= m.x2 >= 1.0)
        m.cvar = Constraint(expr=m.eta + inv*pj*sum(m.v[j] for j in m.S) <= kappa)
        ipopt_solve(m)
        snapshot = {"x1": float(value(m.x1)), "x2": float(value(m.x2))}
        gvec = self.g_eval(snapshot["x1"], snapshot["x2"])
        return snapshot, float(value(m.eta)), float(value(m.obj)), gvec, sum(1 for _ in m.component_data_objects(pyo.Var, active=True)), sum(1 for _ in m.component_data_objects(pyo.Constraint, active=True))

    def eval_g(self, snapshot: Dict[str, Any]) -> np.ndarray:
        return self.g_eval(snapshot["x1"], snapshot["x2"])

    def report(self, snapshot: Dict[str, Any], eta: float, cvar: float, obj: float) -> Dict[str, Any]:
        return {"fobj": -(snapshot["x1"] + snapshot["x2"]),
                "x1": snapshot["x1"], "x2": snapshot["x2"]}
    
    def saa_solve(self, alpha: float) -> Dict[str, Any]:
        ...