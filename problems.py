# =================================================
# cvarcc_framework.py 
# Date: 18/08/25
# Authors: Pablo Diaz-Cachinero and Roberto Mínguez
# =================================================

from __future__ import annotations

import sys
from collections.abc import Iterable
from typing import Any, Optional

import numpy as np
import pyomo.environ as pyo
from pyomo.environ import (
    Binary,
    ConcreteModel,
    Constraint,
    NonNegativeReals,
    Objective,
    Reals,
    Suffix,
    Var,
    minimize,
    value,
)

from solvers import gurobi_solve, ipopt_solve

# ==========================
# Utilities
# ==========================

def _all_indices(problem: BaseProblem):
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
    def deterministic_avg(self) -> dict[str, Any]:
        """
        Solve the deterministic approximation of the problem.
        """
        raise NotImplementedError

    def SolveMaster(self, Omega: Iterable[int], kappa: float, alpha: float,
        warm: dict[str, Any] | None) -> tuple[dict[str, Any], float, float, np.ndarray]:
        """
        Solve the restricted master problem with subset of scenarios Ω.
        """
        raise NotImplementedError

    def eval_g(self, snapshot: dict[str, Any]) -> np.ndarray:
        """
        Compute g(x, ξ) for a given solution snapshot.
        """
        raise NotImplementedError

    def report(self, snapshot: dict[str, Any], eta: float, cvar: float, obj: float) -> dict[str, Any]:
        """
        Build the results dictionary for logging and CSV output.
        """
        raise NotImplementedError

    def saa_solve(self, alpha: float) -> dict[str, Any]:
        """
        Solve the Sample Average Approximation formulation.
        """
        raise NotImplementedError
    
    def SolveMasterBootstrap(self, Omega: Iterable[int] | list[Iterable[int]], kappa: float, alpha: float,
            warm: dict[str, Any] | None, bootstrap_samples: list[np.ndarray] | None = None,
            pj_b: list[np.ndarray] | None = None) -> tuple[dict[str, Any], float, float, np.ndarray]:
            """
            Solve the restricted master problem with subset of scenarios Ω and Bootstrap samples.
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

    def g_eval(self, x1: float, x2: float, sample: np.ndarray | list | None = None) -> np.ndarray:
        if sample is None:
            return self.lambda_1*x1 + (self.lambda_2+3.0)*x2 - 5.0
        else:
            return self.lambda_1[sample]*x1 + (self.lambda_2[sample]+3.0)*x2 - 5.0

    def deterministic_avg(self, sample: np.ndarray | list | None = None) -> dict[str, Any]:
        m = ConcreteModel()
        m.x1 = Var(bounds=(-10, 10))
        m.x2 = Var(bounds=(-10, 10))
        m.obj = Objective(expr=-(m.x1 + m.x2), sense=minimize)
        if sample is None:
            m.con = Constraint(expr=self.lambda_1.mean()*m.x1 + (self.lambda_2.mean() + 3)*m.x2 - 5 <= 0)
        else: 
            m.con = Constraint(expr=self.lambda_1[sample].mean()*m.x1 + (self.lambda_2[sample].mean() + 3)*m.x2 - 5 <= 0)
        gurobi_solve(m)
        return {"x1": float(value(m.x1)), "x2": float(value(m.x2))}

    def SolveMaster(self, Omega, kappa, alpha, warm, epsilon=0.0, D=None, samples=None):
        if samples is None:
            S = self.ne
            pj = 1.0/S
            lam1, lam2 = self.lambda_1, self.lambda_2
        else:
            S = len(samples)
            pj = 1.0/S
            # Local index j in range(S) -> scenario samples[j] (same order as D)
            lam1, lam2 = self.lambda_1[samples], self.lambda_2[samples]
        inv = 1.0/(1.0 - alpha)

        Omega_set = set(Omega)
        is_full = (len(Omega_set) == S and Omega_set == set(range(S)))
        O = range(S) if is_full else sorted(Omega_set)

        m = ConcreteModel()
        m.S = O
        m.R = range(S) # Wasserstein DRO: every origin r keeps z_r, also outside Omega (eq. 13)

        if warm is None:
            m.x1 = Var(bounds=(-10, 10))
            m.x2 = Var(bounds=(-10, 10))
        else:
            m.x1 = Var(bounds=(-10, 10), initialize=float(warm.get("x1", 0.0)))
            m.x2 = Var(bounds=(-10, 10), initialize=float(warm.get("x2", 0.0)))

        m.eta= Var(domain=Reals)
        m.v  = Var(m.S, domain=NonNegativeReals)
        m.obj= Objective(expr=-(m.x1 + m.x2), sense=minimize)

        # Wasserstein DRO Problem
        if epsilon > 0:
            m.z = Var(m.R, domain=NonNegativeReals)
            m.lamb = Var(domain=NonNegativeReals)
        
        m.viol = Constraint(m.S, rule=lambda mm, j:
            mm.v[j] >= lam1[j]*mm.x1 + (lam2[j]+3)*mm.x2 - 5 - mm.eta)
        if epsilon > 0:
            m.wass_var = Constraint(
                m.R, m.S, rule = lambda mm, r, s:
                mm.z[r] >= mm.v[s]-mm.lamb*D[r, s]
            )
            # sum over ALL origins r with the original weights (no renormalisation): the mass of the
            # scenarios outside Omega can still be moved towards Omega
            m.cvar = Constraint(expr=m.eta + inv*(m.lamb*epsilon + pj*sum(m.z[r] for r in m.R)) <= kappa)
        else:
            m.cvar = Constraint(expr=m.eta + inv*pj*sum(m.v[j] for j in m.S) <= kappa)
        gurobi_solve(m)
        snapshot = {"x1": float(value(m.x1)), "x2": float(value(m.x2))}
        gvec = self.g_eval(snapshot["x1"], snapshot["x2"], samples)
        return snapshot, float(value(m.eta)), float(value(m.obj)), gvec, sum(1 for _ in m.component_data_objects(pyo.Var, active=True)), sum(1 for _ in m.component_data_objects(pyo.Constraint, active=True))

    def compute_distances(self, norm: float = 2, samples=None) -> np.ndarray:
        """
        Pairwise distance matrix between scenarios of certain norm.
        """
        if samples is None:
            P = np.column_stack((self.lambda_1, self.lambda_2))   # (S, 2) 
        else:
            P = np.column_stack((self.lambda_1[samples], self.lambda_2[samples]))   # (n_samples, 2) 
        if P.ndim == 1:
            P = P[:, None]              # (n,) -> (n, 1)
        diff = np.abs(P[:, None, :] - P[None, :, :])   # (n, n, d)
        if np.isinf(norm):
            return diff.max(axis=-1)
        return (diff ** norm).sum(axis=-1) ** (1 / norm)

    def eval_g(self, snapshot: dict[str, Any], sample: np.ndarray | list | None = None) -> np.ndarray:
        return self.g_eval(snapshot["x1"], snapshot["x2"], sample)

    def report(self, snapshot: dict[str, Any], eta: float, cvar: float, obj: float) -> dict[str, Any]:
        return {"fobj": -(snapshot["x1"] + snapshot["x2"]),
                "x1": snapshot["x1"], "x2": snapshot["x2"]}

    def saa_solve(self, alpha: float) -> dict[str, Any]:
        S = self.ne
        lam1, lam2 = self.lambda_1, self.lambda_2
        X1_MAX = X2_MAX = 20.0
        bigM = max(0.0, float(np.max(lam1*X1_MAX + (lam2+3.0)*X2_MAX - 5.0)))
        m = ConcreteModel()
        m.x1  = Var()
        m.x2  = Var()
        m.yi  = Var(range(S), domain=Binary)
        m.obj = Objective(expr=-(m.x1 + m.x2), sense=minimize)
        m.cons = Constraint(range(S), rule=lambda mm,j:
            lam1[j]*mm.x1 + (lam2[j]+3)*mm.x2 - 5 <= bigM*mm.yi[j])
        m.prob = Constraint(expr=sum(m.yi[j] for j in range(S))/S <= (1-alpha))
        results = gurobi_solve(m)
        x1_opt = float(value(m.x1)); x2_opt = float(value(m.x2))
        fobj   = float(value(m.obj))
        g_vals = lam1*x1_opt + (lam2+3.0)*x2_opt - 5.0
        z_vals = np.maximum(0.0, g_vals)
        cvar   = z_vals.mean()/(1-alpha)
        cc_prob = sum(1-m.yi[j].value for j in range(S)) / S

        lb = results.problem.lower_bound
        ub = results.problem.upper_bound
        if (lb is not None and ub is not None
                and np.isfinite(lb) and np.isfinite(ub) and ub != 0):
            mip_gap = abs(ub - lb) / abs(ub)
        else:
            mip_gap = float("nan")

        # Save x* to pickle file for analysis use
        with open(f"pickle/prob1_saa_solution_{S}_{alpha}.pkl", "wb") as f:
            import pickle
            pickle.dump({"x1": x1_opt, "x2": x2_opt}, f)

        return {"fobj": fobj, "x1": x1_opt, "x2": x2_opt, "VaR": None, "CVaR": cvar, 
                "nvars": sum(1 for _ in m.component_data_objects(Var, active=True)),
                "ncons": sum(1 for _ in m.component_data_objects(Constraint, active=True)),
                "CC_prob": cc_prob,
                "H": np.quantile(g_vals, alpha, method="inverted_cdf"),
                "Status": str(results.solver.termination_condition), "MIPGap": mip_gap, "ObjBound": lb}

    def SolveMasterBootstrap(self, Omega, kappa, alpha, warm, bootstrap_samples, pj_b):
        """
        Restricted master with bootstrap samples.

        Omega : set or list of sets
            - set: the same scenario set for every bootstrap sample.
            - list of sets: Omega[b] is the scenario set of bootstrap_samples[b]
                (same length and order as bootstrap_samples / pj_b).
        Only the scenarios with positive weight pj_b[b][j] > 0 enter the model: when
        pj_b[b][j] = 0, v[b, j] does not appear in the CVaR constraint of sample b.
        """
        S = self.ne
        inv = 1.0/(1.0 - alpha)
        B = range(len(bootstrap_samples))

        # Omega: one set shared by every sample, or a list with one set per sample
        if isinstance(Omega, (set, frozenset, range)):
            list_Omega = [set(Omega) for _ in B]
        else:
            list_Omega = [set(o) for o in Omega]
            if len(list_Omega) != len(B):
                raise ValueError(f"Omega has {len(list_Omega)} sets but there are {len(B)} bootstrap samples")

        # Scenarios of each sample with positive weight, and the pairs (b, j) of the model
        Omega_b = {b: sorted(j for j in list_Omega[b] if pj_b[b][j] > 0) for b in B}
        pairs = [(b, j) for b in B for j in Omega_b[b]]

        m = ConcreteModel()
        m.B = pyo.Set(initialize=list(B))
        m.BS = pyo.Set(dimen=2, initialize=pairs)     # pairs (b, j) with j in Omega_b

        if warm is None:
            m.x1 = Var(bounds=(-10, 10))
            m.x2 = Var(bounds=(-10, 10))
        else:
            m.x1 = Var(bounds=(-10, 10), initialize=float(warm.get("x1", 0.0)))
            m.x2 = Var(bounds=(-10, 10), initialize=float(warm.get("x2", 0.0)))

        m.eta= Var(m.B, domain=Reals)
        m.v  = Var(m.BS, domain=NonNegativeReals)
        m.obj= Objective(expr=-(m.x1 + m.x2), sense=minimize)

        m.viol = Constraint(m.BS, rule=lambda mm, b, j:
            mm.v[b, j] >= self.lambda_1[j]*mm.x1 + (self.lambda_2[j]+3)*mm.x2 - 5 - mm.eta[b])

        def cvar_rule(mm, b):
            return mm.eta[b] + inv*sum(pj_b[b][j]*mm.v[b, j] for j in Omega_b[b]) <= kappa
        m.cvar = Constraint(m.B, rule=cvar_rule)
        # m.cvar = Constraint(expr=m.eta + inv*pj*sum(m.v[j] for j in m.S) <= kappa)

        # m.pis = Var(m.B, m.S, domain=Reals, bounds=(0, 1))
        # def dual_cvar_rule(mm, b):
        #     return inv * sum(mm.pis[b, j]*(self.lambda_1[j]*mm.x1 + (self.lambda_2[j]+3)*mm.x2 - 5) for j in mm.S) <= kappa
        # m.dual_cvar = Constraint(m.B, rule=dual_cvar_rule)
        # def dual_pis_rule(mm, b):
        #     return sum(mm.pis[b, j] for j in mm.S) == 1 - alpha
        # m.dual_pis = Constraint(m.B, rule=dual_pis_rule)
        # def dual_pis_upper_bounds(mm, b, j):
        #     return mm.pis[b, j] <= pj_b[b][j]
        # m.dual_pis_bounds = Constraint(m.B, m.S, rule=dual_pis_upper_bounds)
        m.dual = Suffix(direction=Suffix.IMPORT)

        gurobi_solve(m)
        snapshot = {"x1": float(value(m.x1)), "x2": float(value(m.x2))}
        gvec = self.g_eval(snapshot["x1"], snapshot["x2"])

        cvars = [value(m.eta[b]) + inv*sum(pj_b[b][j]*value(m.v[b, j]) for j in Omega_b[b]) for b in m.B]
        arg_max_cvar = np.argmax(cvars) # Muestra boostrap que domina el CVaR
        duales_activos = [b for b in m.B if abs(m.dual[m.cvar[b]]) > 1e-5]
        print(f"CVaR Dominante en base a duales {duales_activos}", file=sys.stderr)
        max_cvar = cvars[arg_max_cvar]
        # max_cvar = kappa

        return snapshot, float(value(m.obj)), gvec, max_cvar, arg_max_cvar, sum(1 for _ in m.component_data_objects(pyo.Var, active=True)), sum(1 for _ in m.component_data_objects(pyo.Constraint, active=True))
    
    def SolveMasterCR(self, Omega, kappa, alpha, warm, epsilon=0.0, norm=1, scale=None, samples=None):
        """
        Restricted master problem of the Wasserstein DRO with moving locations (CR ball).

        B^CR = {Q on R^2 : W(P_hat, Q) <= epsilon}, ground metric
            ||Delta|| = || (Delta_1/s_1, Delta_2/s_2) ||_norm,   s = scale (default (1, 1)).

        g(x, xi) = a(x)^T xi + b(x) with a(x) = (x1, x2), b(x) = 3*x2 - 5, and Xi = R^2, so by
        Proposition 2(i):
            sup_{Q in B^CR} CVaR_p^Q(g) = CVaR_p^{P_hat}(g) + epsilon/(1-p) * ||a(x)||_*,
            ||a(x)||_* = || (s_1*x1, s_2*x2) ||_{norm*},   1/norm + 1/norm* = 1.
        The master is the nominal CVaR master plus ONE variable lamb >= ||a(x)||_*:
            eta + 1/(1-p) * ( sum_{j in Omega} p_j v_j + epsilon*lamb ) <= kappa
            v_j >= g_j(x) - eta,  v_j >= 0,                       j in Omega
            lamb >= ||(s_1*x1, s_2*x2)||_*
        norm = 1 or np.inf: LP.  norm = 2: second-order cone (Gurobi solves it as SOCP).
        Neither the distance matrix D nor the variables z_r of every origin are needed.

        Active set: dropping scenarios only drops terms v_j >= 0, so the problem over Omega is a
        relaxation of the full one. Oracle at x_Omega: worst-case CVaR = nominal CVaR of ALL the
        scenarios + epsilon/(1-p)*||a(x_Omega)||_*, and the worst-case tail is the nominal tail.

        alpha is the probability level p (as in SolveMaster). Returns the same tuple as SolveMaster.
        """
        if samples is None:
            S = self.ne
            lam1, lam2 = self.lambda_1, self.lambda_2
        else:
            S = len(samples)
            lam1, lam2 = self.lambda_1[samples], self.lambda_2[samples]
        pj = 1.0/S
        inv = 1.0/(1.0 - alpha)
        s1, s2 = (1.0, 1.0) if scale is None else (float(scale[0]), float(scale[1]))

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

        m.eta = Var(domain=Reals)
        m.v   = Var(m.S, domain=NonNegativeReals)
        m.obj = Objective(expr=-(m.x1 + m.x2), sense=minimize)

        m.viol = Constraint(m.S, rule=lambda mm, j:
            mm.v[j] >= lam1[j]*mm.x1 + (lam2[j]+3)*mm.x2 - 5 - mm.eta)

        if epsilon > 0:
            # lamb >= ||a(x)||_*  with  a(x) = (x1, x2) scaled by the ground metric
            m.lamb = Var(domain=NonNegativeReals)
            a = (s1*m.x1, s2*m.x2)
            if norm == 1:                    # dual norm l_inf: lamb >= |a_k|
                m.dual_norm = pyo.ConstraintList()
                for ak in a:
                    m.dual_norm.add(m.lamb >= ak)
                    m.dual_norm.add(m.lamb >= -ak)
            elif np.isinf(norm):             # dual norm l_1: lamb >= |a_1| + |a_2|
                m.K = range(2)
                m.t = Var(m.K, domain=NonNegativeReals)
                m.abs_pos = Constraint(m.K, rule=lambda mm, k: mm.t[k] >= a[k])
                m.abs_neg = Constraint(m.K, rule=lambda mm, k: mm.t[k] >= -a[k])
                m.dual_norm = Constraint(expr=m.lamb >= sum(m.t[k] for k in m.K))
            elif norm == 2:                  # dual norm l_2: second-order cone
                m.dual_norm = Constraint(expr=a[0]**2 + a[1]**2 <= m.lamb**2)
            else:
                raise ValueError("norm must be 1, 2 or np.inf")

            m.cvar = Constraint(expr=m.eta + inv*(pj*sum(m.v[j] for j in m.S) + epsilon*m.lamb) <= kappa)
        else:
            m.cvar = Constraint(expr=m.eta + inv*pj*sum(m.v[j] for j in m.S) <= kappa)

        gurobi_solve(m)
        snapshot = {"x1": float(value(m.x1)), "x2": float(value(m.x2))}
        gvec = self.g_eval(snapshot["x1"], snapshot["x2"], samples)
        return snapshot, float(value(m.eta)), float(value(m.obj)), gvec, sum(1 for _ in m.component_data_objects(pyo.Var, active=True)), sum(1 for _ in m.component_data_objects(pyo.Constraint, active=True))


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
        return x2 - self.lambda_1*(x1**2) - x1 - self.lambda_2

    def deterministic_avg(self) -> dict[str, Any]:
        m = ConcreteModel()
        m.x1 = Var(bounds=(-5,5))
        m.x2 = Var(bounds=(-5,5))
        m.obj= Objective(expr=m.x1**2 + m.x2**2, sense=minimize)
        m.con= Constraint(expr=m.x2 - float(self.lambda_1.mean())*(m.x1**2) - m.x1 - float(self.lambda_2.mean()) <= 0)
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
            m.x1 = Var(bounds=(-5, 5))
            m.x2 = Var(bounds=(-5, 5))
        else:
            m.x1 = Var(bounds=(-5, 5), initialize=float(warm.get("x1", 1.0)))
            m.x2 = Var(bounds=(-5, 5), initialize=float(warm.get("x2", 0.0)))


        m.eta= Var(domain=Reals)
        m.v  = Var(m.S, domain=NonNegativeReals)
        m.obj= Objective(expr=m.x1**2 + m.x2**2, sense=minimize)
        m.viol=Constraint(m.S, rule=lambda mm, j:
            mm.v[j] >= mm.x2 - self.lambda_1[j]*(mm.x1**2) - mm.x1 - self.lambda_2[j] - mm.eta)
        m.cvar=Constraint(expr=m.eta + inv*pj*sum(m.v[j] for j in m.S) <= kappa)
        gurobi_solve(m)
        snapshot = {"x1": float(value(m.x1)), "x2": float(value(m.x2))}
        gvals = self.g_eval(snapshot["x1"], snapshot["x2"])
        return snapshot, float(value(m.eta)), float(value(m.obj)), gvals, sum(1 for _ in m.component_data_objects(pyo.Var, active=True)), sum(1 for _ in m.component_data_objects(pyo.Constraint, active=True))

    def eval_g(self, snapshot: dict[str, Any]) -> np.ndarray:
        return self.g_eval(snapshot["x1"], snapshot["x2"])

    def report(self, snapshot: dict[str, Any], eta: float, cvar: float, obj: float) -> dict[str, Any]:
        return {"fobj": snapshot["x1"]**2 + snapshot["x2"]**2,
                "x1": snapshot["x1"], "x2": snapshot["x2"]}

    def saa_solve(self, alpha: float) -> dict[str, Any]:
        ne = self.ne
        lam1, lam2 = self.lambda_1, self.lambda_2
        bigM = 20.0
        m = ConcreteModel()
        m.x1  = Var(bounds=(-5, 5))
        m.x2  = Var(bounds=(-5, 5))
        m.yi  = Var(range(ne), domain=Binary)
        m.obj = Objective(expr= m.x1**2 + m.x2**2, sense=minimize)
        m.cons = Constraint(range(ne), rule=lambda mm,j:
            mm.x2 - lam1[j]*(mm.x1**2) - mm.x1 -lam2[j] <= bigM*mm.yi[j])
        m.prob = Constraint(expr=sum(m.yi[j] for j in range(ne))/ne <= (1-alpha))
        results = gurobi_solve(m)
        x1_opt = float(value(m.x1))
        x2_opt = float(value(m.x2))
        fobj   = float(value(m.obj))
        g_vals = x2_opt - lam1*(x1_opt**2) - x1_opt - lam2
        z_vals = np.maximum(0.0, g_vals)
        cvar   = z_vals.mean()/(1-alpha)
        cc_prob = sum(1-m.yi[j].value for j in range(ne)) / ne

        lb = results.problem.lower_bound
        ub = results.problem.upper_bound
        if (lb is not None and ub is not None
                and np.isfinite(lb) and np.isfinite(ub) and ub != 0):
            mip_gap = abs(ub - lb) / abs(ub)
        else:
            mip_gap = float("nan")

        # Save x* to pickle file for analysis use
        with open(f"pickle/prob2_saa_solution_{ne}_{alpha}.pkl", "wb") as f:
            import pickle
            pickle.dump({"x1": x1_opt, "x2": x2_opt}, f)

        return {"fobj": fobj, "x1": x1_opt, "x2": x2_opt, "VaR": None, "CVaR": cvar, 
                "nvars": sum(1 for _ in m.component_data_objects(Var, active=True)),
                "ncons": sum(1 for _ in m.component_data_objects(Constraint, active=True)),
                "CC_prob": cc_prob, 
                "H": np.quantile(g_vals, alpha, method="inverted_cdf"),
                "Status": str(results.solver.termination_condition), "MIPGap": mip_gap, "ObjBound": lb}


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

    def deterministic_avg(self) -> dict[str, Any]:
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

    def eval_g(self, snapshot: dict[str, Any]) -> np.ndarray:
        return self.g_eval(snapshot["x1"], snapshot["x2"])

    def report(self, snapshot: dict[str, Any], eta: float, cvar: float, obj: float) -> dict[str, Any]:
        return {"fobj": snapshot["x1"] + snapshot["x2"],
                "x1": snapshot["x1"], "x2": snapshot["x2"]}

    def saa_solve(self, alpha: float) -> dict[str, Any]:
        S = self.ne
        w1, w2 = self.w1, self.w2
        bigM = 7.0
        m = ConcreteModel()
        m.x1  = Var(domain=NonNegativeReals)
        m.x2  = Var(domain=NonNegativeReals)
        m.g   = Var(range(S))
        m.y   = Var(range(S), domain=Binary)
        m.obj = Objective(expr=m.x1 + m.x2, sense=minimize)
        m.gA  = Constraint(range(S), rule=lambda mm,j: mm.g[j] >= 7.0 - w1[j]*mm.x1 - mm.x2)
        m.gB  = Constraint(range(S), rule=lambda mm,j: mm.g[j] >= 4.0 - w2[j]*mm.x1 - mm.x2)
        m.gM  = Constraint(range(S), rule=lambda mm,j: mm.g[j] <= bigM*mm.y[j])
        m.prob = Constraint(expr=sum(m.y[j] for j in range(S))/S <= (1-alpha))
        results = gurobi_solve(m)
        x1_opt = float(value(m.x1))
        x2_opt = float(value(m.x2))
        fobj   = float(value(m.obj))
        g_vals = np.maximum(7.0 - w1*x1_opt - x2_opt, 4.0 - w2*x1_opt - x2_opt)
        z_vals = np.maximum(g_vals, 0.0)
        cvar   = z_vals.mean()/(1-alpha)
        cc_prob = sum(1-m.y[j].value for j in range(S)) / S

        lb = results.problem.lower_bound
        ub = results.problem.upper_bound
        if (lb is not None and ub is not None
                and np.isfinite(lb) and np.isfinite(ub) and ub != 0):
            mip_gap = abs(ub - lb) / abs(ub)
        else:
            mip_gap = float("nan")

        # Save x* to pickle file for analysis use
        with open(f"pickle/prob3_saa_solution_{S}_{alpha}.pkl", "wb") as f:
            import pickle
            pickle.dump({"x1": x1_opt, "x2": x2_opt}, f)

        return {"fobj": fobj, "x1": x1_opt, "x2": x2_opt, "VaR": None, "CVaR": cvar, 
                "nvars": sum(1 for _ in m.component_data_objects(Var, active=True)),
                "ncons": sum(1 for _ in m.component_data_objects(Constraint, active=True)),
                "CC_prob": cc_prob, 
                "H": np.quantile(g_vals, alpha, method="inverted_cdf"),
                "Status": str(results.solver.termination_condition), "MIPGap": mip_gap, "ObjBound": lb}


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

    def deterministic_avg(self) -> dict[str, Any]:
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

    def eval_g(self, snapshot: dict[str, Any]) -> np.ndarray:
        return self.compute_scenario_violations(snapshot["x1"], snapshot["x2"], snapshot["x3"])

    def report(self, snapshot: dict[str, Any], eta: float, cvar: float, obj: float) -> dict[str, Any]:
        return {"fobj": obj, "x1": snapshot["x1"], "x2": snapshot["x2"], "x3": snapshot["x3"]}

    def saa_solve(self, alpha: float) -> dict[str, Any]:
        S, T = self.S, self.T
        c1, c2, c3 = self.c
        bigM = 25_000

        m = ConcreteModel()
        m.Tset = range(T)
        m.Sset = range(S)
        m.x1  = Var(m.Tset, domain=NonNegativeReals)
        m.x2  = Var(m.Tset, domain=NonNegativeReals)
        m.x3  = Var(m.Tset, domain=NonNegativeReals)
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

        m.gMinusEta  = Constraint(m.Sset, rule=lambda mm, j: mm.g[j] <= bigM*mm.y[j])
        m.prob       = Constraint(expr=sum(m.y[j] for j in m.Sset)/S <= (1-alpha))

        results = gurobi_solve(m)

        fobj    = float(value(m.obj))
        x1_sol  = np.array([float(value(m.x1[t])) for t in m.Tset])
        x2_sol  = np.array([float(value(m.x2[t])) for t in m.Tset])
        x3_sol  = np.array([float(value(m.x3[t])) for t in m.Tset])

        g_vals   = self.compute_scenario_violations(x1_sol, x2_sol, x3_sol)
        cvar_opt = np.mean(np.maximum(0.0, g_vals)) / (1.0 - alpha)
        cc_prob = sum(1-m.y[j].value for j in m.Sset) / S

        lb = results.problem.lower_bound
        ub = results.problem.upper_bound
        if (lb is not None and ub is not None
                and np.isfinite(lb) and np.isfinite(ub) and ub != 0):
            mip_gap = abs(ub - lb) / abs(ub)
        else:
            mip_gap = float("nan")

        # Save x* to pickle file for analysis use
        with open(f"pickle/prob4_saa_solution_{S}_{alpha}.pkl", "wb") as f:
            import pickle
            pickle.dump({"x1": x1_sol, "x2": x2_sol, "x3": x3_sol}, f)

        return {"fobj": fobj, "VaR": None, "CVaR": cvar_opt, 
                "nvars": sum(1 for _ in m.component_data_objects(Var, active=True)),
                "ncons": sum(1 for _ in m.component_data_objects(Constraint, active=True)),
                "CC_prob": cc_prob, 
                "H": np.quantile(g_vals, alpha, method="inverted_cdf"),
                "Status": str(results.solver.termination_condition), "MIPGap": mip_gap, "ObjBound": lb}


# ==========================
# Problem 5
# ==========================

class Problem5(BaseProblem):
    name = "prob5"

    def sample_random(self, seed: int, ne: int):
        np.random.seed(seed)
        self.ne = ne
        self.lambda_1 = np.random.normal( 0.0, 1.0, ne)
        self.lambda_2 = np.random.normal( 0.0, 2.0, ne)

    def g_eval(self, x1: float, x2: float, x3: float) -> np.ndarray:
        g1 = -x1 + self.lambda_1 + 5*x2*self.lambda_2 - 2*x3*(self.lambda_1 - self.lambda_2)**2
        g2 = -x1*(1 - self.lambda_2) + x2*self.lambda_1**2 - x3*self.lambda_1**3
        return np.maximum(g1, g2)

    def deterministic_avg(self) -> dict[str, Any]:
        m = ConcreteModel()
        m.x1 = Var(bounds=(0.5, 4))
        m.x2 = Var(bounds=(-2, 2))
        m.x3 = Var(bounds=(-0.3, 0.3))
        m.obj= Objective(
            expr=m.x1+m.x1**2 + m.x2+m.x2**2 + m.x3+m.x3**2,
            sense=minimize
        )
        m.con1= Constraint(
            expr=-m.x1 + self.lambda_1.mean() + 5*m.x2*self.lambda_2.mean() - 2*m.x3*(self.lambda_1.mean() - self.lambda_2.mean())**2 <= 0
        )
        m.con2= Constraint(
            expr=-m.x1*(1 - self.lambda_2.mean()) + m.x2*self.lambda_1.mean()**2 - m.x3*self.lambda_1.mean()**3 <= 0
            )
        gurobi_solve(m)
        return {"x1": float(value(m.x1)), "x2": float(value(m.x2)), "x3": float(value(m.x3))}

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
            m.x1 = Var(bounds=(0.5, 4))
            m.x2 = Var(bounds=(-2, 2))
            m.x3 = Var(bounds=(-0.3, 0.3))
        else:
            m.x1 = Var(bounds=(0.5, 4), initialize=float(warm.get("x1", 4.0)))
            m.x2 = Var(bounds=(-5, 5),  initialize=float(warm.get("x2", -0.2)))
            m.x3 = Var(bounds=(-0.3, 0.3),  initialize=float(warm.get("x3", 0.09)))

        m.eta= Var(domain=Reals)
        m.v  = Var(m.S, domain=NonNegativeReals)
        m.obj= Objective(expr=m.x1+m.x1**2 + m.x2+m.x2**2 + m.x3+m.x3**2, sense=minimize)
        def viol1(mm, j):
            return mm.v[j] >= -mm.x1 + self.lambda_1[j] + 5*mm.x2*self.lambda_2[j] - 2*mm.x3*(self.lambda_1[j] - self.lambda_2[j])**2 - mm.eta
        def viol2(mm, j):
            return mm.v[j] >= -mm.x1*(1 - self.lambda_2[j]) + mm.x2*self.lambda_1[j]**2 - mm.x3*self.lambda_1[j]**3 - mm.eta
        m.viol1=Constraint(m.S, rule=viol1)
        m.viol2=Constraint(m.S, rule=viol2)
        m.cvar=Constraint(expr=m.eta + inv*pj*sum(m.v[j] for j in m.S) <= kappa)
        gurobi_solve(m)
        snapshot = {"x1": float(value(m.x1)), "x2": float(value(m.x2)), "x3": float(value(m.x3))}
        gvals = self.g_eval(snapshot["x1"], snapshot["x2"], snapshot["x3"])
        return snapshot, float(value(m.eta)), float(value(m.obj)), gvals, sum(1 for _ in m.component_data_objects(pyo.Var, active=True)), sum(1 for _ in m.component_data_objects(pyo.Constraint, active=True))

    def eval_g(self, snapshot: dict[str, Any]) -> np.ndarray:
        return self.g_eval(snapshot["x1"], snapshot["x2"], snapshot["x3"])

    def report(self, snapshot: dict[str, Any], eta: float, cvar: float, obj: float) -> dict[str, Any]:
        return {"fobj": snapshot["x1"]**2 + snapshot["x2"]**2,
                "x1": snapshot["x1"], "x2": snapshot["x2"], "x3": snapshot["x3"]}

    def saa_solve(self, alpha: float) -> dict[str, Any]:
        ne = self.ne
        lam1, lam2 = self.lambda_1, self.lambda_2
        bigM = 20.0
        m = ConcreteModel()
        m.x1  = Var(bounds=(0.0, 5))
        m.x2  = Var(bounds=(-5, 5))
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
        cc_prob = sum(1 for j in range(ne) if m.yi[j].value >= 0.5) / ne

        return {"fobj": fobj, "x1": x1_opt, "x2": x2_opt, "VaR": eta_opt, "CVaR": cvar, 
                "nvars": sum(1 for _ in m.component_data_objects(Var, active=True)),
                "ncons": sum(1 for _ in m.component_data_objects(Constraint, active=True)),
                "CC_prob": cc_prob, 
                "H": np.quantile(g_vals, alpha, method="inverted_cdf")}