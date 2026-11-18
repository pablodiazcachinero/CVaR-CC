from __future__ import annotations

from collections.abc import Iterable
from typing import Any
import sys

import numpy as np

from logger import get_logger
from problems import BaseProblem, _all_indices
from solvers import VarCvarLPCache

# =============================================================================
# This part implements the methodology used in the paper where all methods
# are included in the same function CVaRCC.
#
# Methodology:
# 1. CVaRCC                 -> Methodology 1: CVaRCC
# 2. methodology_5_saa      -> Methodology 5: Sample Average Approximation 
#
# =============================================================================

# ===========================================
# Auxiliar: weighted VaR/CVaR and tail sets
# ===========================================


def _weighted_var_cvar(g: np.ndarray, w: np.ndarray, p: float) -> tuple[float, float]:
    """
    Full-support VaR (lower p-quantile) and CVaR of the losses g under the
    scenario weights w (assumed to sum to 1, e.g. bootstrap weights bincount/S).

    CVaR is evaluated with the Rockafellar-Uryasev formula at eta = VaR, which is
    a minimizer of eta + 1/(1-p) * sum_j w_j (g_j - eta)^+.
    """
    var = float(np.quantile(g, p, method="inverted_cdf", weights=w))
    cvar = var + float(np.sum(w * np.maximum(g - var, 0.0))) / (1.0 - p)
    return var, cvar


def _weighted_tail(g: np.ndarray, w: np.ndarray, p: float, tol: float = 1e-12) -> set[int]:
    """
    Tail set T_p(x) of the losses g under the scenario weights w: scenarios with
    positive weight whose loss is >= the loss at which the cumulative weight
    (losses sorted in decreasing order) first reaches 1-p. Its weighted mass is
    always >= 1-p, so the restricted master built on it is a valid (bounded) relaxation.
    """
    pos = np.flatnonzero(w > 0)
    order = pos[np.argsort(-g[pos], kind="stable")]
    cw = np.cumsum(w[order])
    k = min(int(np.searchsorted(cw, (1.0 - p) - tol)), len(order) - 1)
    thr = g[order[k]]
    return set(pos[g[pos] >= thr].tolist())


# ======================
# Auxiliar: ActiveSetCG
# ======================


def ActiveSetCG(
    problem: BaseProblem,
    p: float,
    kappa: float,
    Omega: set,
    warm: Any = None,
    max_iter: int = 100,
    log: Any = None,
    active_boost_samples: list[np.ndarray] | None = None,
    boost_probs: list[np.ndarray] | None = None
) -> tuple[dict[str, Any], float, float, Iterable, int, np.ndarray, float, int, int]:
    """
    Solve Master Problem using Active Set in case the set Omega is not the full set of scenarios. 
    The method iteratively adds scenarios to the active set until the CVaR constraint is satisfied.

    Parameters
    ----------
    problem : BaseProblem
        Problem to solve
    p : float
        Chance-constraint probability level, must be in (0,1) 
    kappa : float
        Bound for CVaR-calibrated path
    Omega : Iterable[int]
        Initial set of scenarios to consider
    warm : Any, optional
        Warm-start, by default None
    max_iter : int, optional
        Maximum number of iterations, by default 100
    log : Any, optional
        log, by default None

    Returns
    -------
    Tuple[Dict[str, Any], float, float, Iterable, int, np.ndarray, float, int, int]
        _description_
    warm : Dict[str, Any]
        Solution of the master problem
    H : float
        Value of the quantile at the solution for kappa
    obj : float
        Objective function value of Master Problem
    Omega : Iterable
        Final set of scenarios used in the solution
    r : int
        Number of iterations performed
    g : np.ndarray
        Losses at the solution for kappa
    cvar : float
        CVaR value at the solution for kappa
    nvars : int
        Number of variables in the Master Problem
    ncons : int
        Number of constraints in the Master Problem
    """

    if getattr(problem, "ne", None) is not None:
        ne_problem = problem.ne
    if getattr(problem, "S",  None) is not None:
        ne_problem = problem.S
    Omega = set(Omega)
    warm = dict(warm) if warm is not None else None

    if log is not None:
        log.info(f"Active set method: kappa = {kappa}, p = {p}, max_iter = {max_iter}.")

    if active_boost_samples is not None:
        use_boostMaster = True
    else:
        use_boostMaster = False
    
    
    cvar_tol = 1e-6

    # Apply active set method
    r = 0
    while r < max_iter:
        r += 1
        if log is not None: 
            log.info(f"AS-Iter {r}: Active scen {len(list(Omega))} of {ne_problem} scenarios.")
        # g_r is the losses over the full scenario set
        if use_boostMaster:
            # The CVaR returned by SolveMasterBootstrap is computed only over Omega (restricted master),
            # so it is <= kappa by construction and cannot be used to certify the full CVaR constraint.
            warm, obj_r, g_r, _, _, nvars_r, ncons_r = problem.SolveMasterBootstrap(Omega, kappa, p, warm, active_boost_samples, boost_probs)
        else:
            warm, _, obj_r, g_r, nvars_r, ncons_r = problem.SolveMaster(Omega, kappa, p, warm=warm)
        g_r = np.asarray(g_r, dtype=float)

        if use_boostMaster:
            # Full-support VaR/CVaR under every weight vector in S_in: H_rob = max VaR, CVaR_rob = max CVaR
            var_cvar_b = [_weighted_var_cvar(g_r, w_b, p) for w_b in boost_probs]
            H_r = max(v for v, _ in var_cvar_b)
            cvar_r = max(c for _, c in var_cvar_b)
        else:
            eta_r, cvar_r = VarCvarLPCache(ne_problem, p).solve(g_r)
            H_r = np.quantile(g_r, p, method="inverted_cdf")

        if log is not None: 
            log.info(f"AS-Iter {r}:  CVaR = {cvar_r}, kappa = {kappa}.")
        if cvar_r <= kappa:
            if log is not None:
                log.info("         full-CVaR optimality reached.")
            return warm, H_r, obj_r, Omega, r, g_r, cvar_r, nvars_r, ncons_r
        
        else:
            if use_boostMaster:
                # Union of the weighted tail sets of all samples in S_in
                tail_scen = set().union(*(_weighted_tail(g_r, w_b, p) for w_b in boost_probs))
            else:
                # Sort losses in decreasing order
                sorted_scen = -np.sort(-g_r)
                # Argmax return the first index where True
                idx_m = np.argmax(np.cumsum(np.ones(ne_problem)) / ne_problem >= 1-p)
                tail_scen = set(np.where(g_r >= sorted_scen[idx_m])[0])
            subset = tail_scen.issubset(Omega)
            Omega.update(tail_scen)
        
        if subset:
            if cvar_r <= kappa + cvar_tol:
                if log is not None:
                    log.info("         No new scenarios to add. Use all.")
                    log.info("         CVaR optimality reached with tolerance 1e-6.")
                    log.info(f"         Difference kappa-CVaR: {kappa-cvar_r}.")
                return warm, H_r, obj_r, Omega, r, g_r, cvar_r, nvars_r, ncons_r
            else:
                if log is not None:
                    log.info("         Numerical Stagnation: No new scenarios to add. Use all.")
                print("Numerical Stagnation: No new scenarios to add. Use all.")
                break
    
    Omega = set(_all_indices(problem))
    if use_boostMaster:
        warm, obj_r, g_r, _, _, nvars_r, ncons_r = problem.SolveMasterBootstrap(Omega, kappa, p, warm, active_boost_samples, boost_probs)
        g_r = np.asarray(g_r, dtype=float)
        var_cvar_b = [_weighted_var_cvar(g_r, w_b, p) for w_b in boost_probs]
        H_r = max(v for v, _ in var_cvar_b)
        cvar_r = max(c for _, c in var_cvar_b)
    else:
        warm, _, obj_r, g_r, nvars_r, ncons_r = problem.SolveMaster(Omega, kappa, p, warm=warm)
        eta_r, cvar_r = VarCvarLPCache(ne_problem, p).solve(g_r)
        H_r = np.quantile(g_r, p, method="inverted_cdf")
    return warm, H_r, obj_r, Omega, r, g_r, cvar_r, nvars_r, ncons_r


# ======================
# Main: CVaRCC
# ======================


def CVaRCC(
    problem: BaseProblem,
    p: float,
    eps_h: float = 1e-6,
    eps_k: float = 1e-6,
    kappa_l: float = 0.0,
    kappa_u: float | None = None,
    unit_slope: bool = True,
    AS: bool = True,
    theta_min: float = 1e-3,
    max_iter: int = 50,
    warm: Any = None,
    logger: bool = True,
    active_boost_samples: list[np.ndarray] | None = None,
    boost_probs: list[np.ndarray] | None = None
) -> dict[str, Any]:
    """
    Solves the Chance-Constratint Optimization problem based on the
    CVaR-Calibrated path approach of *PAPER* developed by V. Collado, 
    P. Díaz-Cachinero and R. Mínguez (2026).
    

    Parameters
    ----------
    problem : BaseProblem
        Problem to solve, see problems.py for details.
    p : float
        Chance-constraint probability level (reliability), must be in (0,1) 
    eps_h : float, optional
        Residual tolerance, by default 1e-6
    eps_k : float, optional
        Bracket tolerance, by default 1e-6
    kappa_l : float, optional
        Lower bound for CVaR-calibrated path, by default 0.0
    kappa_u : float, optional
        Upper bound for CVaR-calibrated path, by default None
    unit_slope : bool, optional
        Whether to apply Unit-Slope Acceleration, by default True
    AS : bool, optional
        Wheter to apply Active-Set, by default True
    theta_min : float, optional
        Minimum damping of Unit-Slope method, by default 1e-3
    max_iter : int, optional
        Maximum number of iterations, by default 50
    warm : Any, optional
        Warm-start solution, by default None
    logger : bool, optional
        Whether to log the solutions, by default True

    Returns
    -------
    Dict[str, Any]
        Dictionary with the solution information


    Raises
    ------
    ValueError
        If the initial bracket does not satisfy H(kappa_l) <= 0 < H(kappa_u)
    """
    
    if logger:
        log = get_logger("CVaRCC", level="INFO")
        log.info("-"*50)
        log.info(f"Starting CVaRCC for problem: {problem.name.upper()}")
        log.info(f"Config: Unit-Slope: {unit_slope}, Active-Set: {AS}")
        log.info(f"p={p}, eps_h={eps_h}, eps_k={eps_k}, max_iter={max_iter}")
        log.info(f"Initial bracket: kappa_l={kappa_l}, kappa_u={kappa_u}")
        log.info(f"theta_min={theta_min}, warm_start={'Yes' if warm is not None else 'No'}")
        log.info("-"*50)

    # Fix scenarios used (ALL)
    if AS:
        warm = problem.deterministic_avg()
        g0 = problem.eval_g(warm)
        if active_boost_samples is not None:
            # Union of the weighted tails of every sample in S_in. With uniform-weight tails the
            # bootstrap mass of Omega can be < 1-p, which makes the restricted CVaR constraint
            # unbounded below in eta (i.e. vacuous) and the master ignores kappa.
            Omega = set().union(*(_weighted_tail(g0, w_b, p) for w_b in boost_probs))
        else:
            sorted_scen = -np.sort(-g0)
            idx_m = np.argmax(np.cumsum(np.ones_like(g0)) / len(g0) >= 1-p)
            Omega = set(np.where(g0 >= sorted_scen[idx_m])[0])
    else:
        Omega = _all_indices(problem)

    # Solve for lower bound
    x_kappa_l, H_l, obj_l, Omega_l, r_l, g_l, cvar_l, nvars_l, ncons_l = ActiveSetCG(
        problem = problem,
        p = p,
        kappa = kappa_l,
        Omega = Omega,
        warm = warm,
        max_iter = 100,
        log = log if logger else None,
        active_boost_samples = active_boost_samples,
        boost_probs = boost_probs
    )

    # Solve for upper bound
    if kappa_u is None:
        kappa_u = 1.0
        x_kappa_u, H_u, obj_u, Omega_u, r_u, g_u, cvar_u, nvars_u, ncons_u = ActiveSetCG(
            problem = problem,
            p = p,
            kappa = kappa_u,
            Omega = Omega_l,
            warm = warm,
            max_iter = 100,
            log = log if logger else None,
            active_boost_samples = active_boost_samples,
            boost_probs = boost_probs
        )
        while H_u <= 1e-6:
            if logger:
                log.info("")
            kappa_u = 2 * kappa_u 
            x_kappa_u, H_u, obj_u, Omega_u, r_u, g_u, cvar_u, nvars_u, ncons_u = ActiveSetCG(
                problem = problem,
                p = p,
                kappa = kappa_u,
                Omega = Omega_l,
                warm = warm,
                max_iter = 100,
                log = log if logger else None,
                active_boost_samples = active_boost_samples,
                boost_probs = boost_probs
            )
    else:
        x_kappa_u, H_u, obj_u, Omega_u, r_u, g_u, cvar_u, nvars_u, ncons_u = ActiveSetCG(
            problem = problem,
            p = p,
            kappa = kappa_u,
            Omega = Omega_l,
            warm = warm,
            max_iter = 100,
            log = log if logger else None,
            active_boost_samples = active_boost_samples,
            boost_probs = boost_probs
        )

        # The given kappa_u is not guaranteed to be unsafe. E.g. in the bootstrap loop, re-solving at the
        # previous kappa* with the CVaR constraints of the new samples gives a more conservative design
        # that may already satisfy every sample in S_in, so H_rob(kappa*) <= 0. In that case kappa_u is
        # a safe endpoint: move the bracket up and expand it until H(kappa_u) > 0.
        step = max(abs(kappa_u - kappa_l), 1e-3)
        n_expand = 0
        while H_l <= 0 and H_u <= 0 and n_expand < max_iter:
            n_expand += 1
            kappa_l = kappa_u
            x_kappa_l, H_l, obj_l, Omega_l, r_l, g_l, cvar_l, nvars_l, ncons_l = (
                x_kappa_u, H_u, obj_u, Omega_u, r_u, g_u, cvar_u, nvars_u, ncons_u
            )
            kappa_u = kappa_l + step
            step *= 2
            if logger:
                log.info(f"H(kappa_u) <= 0: kappa_l <- {kappa_l}, trying kappa_u = {kappa_u}.")
            x_kappa_u, H_u, obj_u, Omega_u, r_u, g_u, cvar_u, nvars_u, ncons_u = ActiveSetCG(
                problem = problem,
                p = p,
                kappa = kappa_u,
                Omega = Omega_l,
                warm = x_kappa_l,
                max_iter = 100,
                log = log if logger else None,
                active_boost_samples = active_boost_samples,
                boost_probs = boost_probs
            )

    Omega = Omega_u

    if logger:
        log.info("Initial bracket:")
        log.info(f"    kappa_l={kappa_l:.7f}, H(kappa_l)={H_l:.7f}, cvar_l={cvar_l:.4f}, |Omega|={len(Omega_l)}")
        log.info(f"    kappa_u={kappa_u:.7f}, H(kappa_u)={H_u:.7f}, cvar_u={cvar_u:.4f}, |Omega|={len(Omega_u)}")

    if H_l > 0 or H_u <= 0:
        raise ValueError(f"Bounds must satisfy H(kappa_l) <= 0 < H(kappa_u). H_l = {H_l}, H_u = {H_u}")
    
    # Update safe incumbent
    x_safe, kappa_safe, H_safe = x_kappa_l, kappa_l, H_l
    cvar_safe, g_safe, obj_safe = cvar_l, g_l, obj_l

    if abs(H_l) <= eps_h:
        cc_prob = np.mean(g_l <= 0)
        rep = problem.report(x_kappa_l, H_l, cvar_l, obj_l)
        rep.update({
            "CVaR": cvar_l, "slope": float('nan'),
            "iters": 0, "nvars": nvars_l, "ncons": ncons_l, 
            "CC_prob": cc_prob, "H": H_l, "kappa": kappa_l
        })
        return rep
    
    n = 0
    # Use to warm-start
    x_kappa_c, kappa_c, H_C = x_kappa_l, kappa_l, H_l
    if unit_slope:
        # Theta arrays [1, 1/2, 1/4, ..., theta_min]
        theta_arrays = np.array([1.0 * (0.5 ** i) for i in range(int(np.floor(np.log2(1/theta_min))) + 1)])

    while kappa_u - kappa_l > eps_k and n < max_iter:
        n += 1

        w_old = kappa_u - kappa_l

        if unit_slope:
            # Trial kappa inside bracket
            kappa_trial_list = kappa_c - theta_arrays * H_C

            # Boolean mask: values inside bracket
            inside = (kappa_trial_list > kappa_l) & (kappa_trial_list < kappa_u)

            # Check if at least one theta satisfies the condition
            if not np.any(inside):
                if logger:
                    log.info(f"Iter {n}: No kappa_trial satisfy the bracket condtion for any theta., kappa_trial={kappa_trial_list}")
                    log.info(f"          Switching to BisectionCVaRCC with bracket kappa_l={kappa_l}, kappa_u={kappa_u}.")
                    log.info(f"          H_l={H_l}, H_u={H_u}.")
                kappa_trial = 0.5 * (kappa_l + kappa_u)
            else:
                # First value that is True in inside
                idx = inside.argmax()
                slope = theta_arrays[idx]
                theta_arrays = theta_arrays[idx:] # If small value of theta is used, discard larger values for next iteration
                kappa_trial = kappa_trial_list[idx]
        else:
            kappa_trial = 0.5 * (kappa_l + kappa_u)
            slope = float('nan')  # Not used in this case

        Omega_trial = Omega_l.union(Omega_u) if AS else Omega
        x_kappa_trial, H_trial, obj_trial, Omega_trial, r_trial, g_trial, cvar_trial, nvars_trial, ncons_trial = ActiveSetCG(
            problem = problem,
            p = p,
            kappa = kappa_trial,
            Omega = Omega_trial,
            warm = x_kappa_c,
            max_iter = 100,
            log = log if logger else None,
            active_boost_samples = active_boost_samples,
            boost_probs = boost_probs                               
        )
        
        if logger:
            log.info("-"*50)
            log.info(f"Iter {n}: w_n: {kappa_u - kappa_l}, theta: {slope:.6f}")
            log.info(f"         kappa_l={kappa_l}, H(kappa_l)={H_l}, cvar_l={cvar_l}")
            log.info(f"         kappa_u={kappa_u}, H(kappa_u)={H_u}, cvar_u={cvar_u}")
            log.info(f"         kappa_t={kappa_trial}, H(kappa_t)={H_trial}, cvar_t={cvar_trial}")


        if H_trial <= 0:
            kappa_l, H_l, Omega_l = kappa_trial, H_trial, Omega_trial
            x_safe, kappa_safe, H_safe = x_kappa_trial, kappa_trial, H_trial
            obj_safe = obj_trial
            nvars_safe, ncons_safe = nvars_trial, ncons_trial
            cvar_safe, g_safe = cvar_trial, g_trial

            if abs(H_trial) <= eps_h:
                cc_prob = np.mean(g_safe <= 0)
                rep = problem.report(x_safe, H_safe, cvar_safe, obj_safe)
                rep.update({
                    "CVaR": cvar_safe, "slope": slope,
                    "iters": n, "nvars": nvars_safe, "ncons": ncons_safe,
                    "CC_prob": cc_prob, "H": H_safe, "kappa": kappa_safe
                })
                return rep
        else:
            kappa_u, H_u, Omega_u = kappa_trial, H_trial, Omega_trial

        if kappa_u - kappa_l >= w_old:
            if logger:
                log.info(f"Iter {n}: No progress in bracket width. Apply bisection.")
            kappa_trial = 0.5 * (kappa_l + kappa_u)
            Omega_trial = Omega_l.union(Omega_u) if AS else Omega

            # Solve Master
            x_kappa_trial, H_trial, obj_trial, Omega_trial, r_trial, g_trial, cvar_trial, nvars_trial, ncons_trial = ActiveSetCG(
                problem = problem,
                p = p,
                kappa = kappa_trial,
                Omega = Omega_trial,
                warm = warm,
                max_iter = 100,
                log = log if logger else None,
                active_boost_samples = active_boost_samples,
                boost_probs = boost_probs                   
            )
            if logger:
                log.info(f"Iter {n}: w_n: {kappa_u - kappa_l}, w_old: {w_old:.6f}")
                log.info(f"         kappa_l={kappa_l}, H(kappa_l)={H_l}, cvar_l={cvar_l}")
                log.info(f"         kappa_u={kappa_u}, H(kappa_u)={H_u}, cvar_u={cvar_u}")
                log.info(f"         kappa_t={kappa_trial}, H(kappa_t)={H_trial}, cvar_t={cvar_trial}")

            if H_trial <= 0:
                kappa_l, H_l, Omega_l = kappa_trial, H_trial, Omega_trial
                x_safe, kappa_safe, H_safe = x_kappa_trial, kappa_trial, H_trial
                obj_safe = obj_trial
                nvars_safe, ncons_safe = nvars_trial, ncons_trial
                cvar_safe, g_safe = cvar_trial, g_trial

                if abs(H_trial) <= eps_h:
                    cc_prob = np.mean(g_safe <= 0)
                    rep = problem.report(x_safe, H_safe, cvar_safe, obj_safe)
                    rep.update({
                        "CVaR": cvar_safe, "slope": slope,
                        "iters": n, "nvars": nvars_safe, "ncons": ncons_safe, 
                        "CC_prob": cc_prob, "H": H_safe, "kappa": kappa_safe
                    })
                    return rep
            else:
                kappa_u, H_u, Omega_u = kappa_trial, H_trial, Omega_trial
        
        x_kappa_c, kappa_c, H_C = x_kappa_trial, kappa_trial, H_trial
        # Crop H_C if positive
        if H_C > 0.0:
                H_C = np.max([H_C, eps_h])
        if logger:
            log.info(f"Iter {n}: Updated bracket: kappa_l={kappa_l}, H(kappa_l)={H_l}, kappa_u={kappa_u}, H(kappa_u)={H_u}")
            log.info(f"         x_kappa_c: {x_kappa_c}, kappa_c={kappa_c}, H_C={H_C}")
            
    cc_prob = np.mean(g_safe <= 0)
    rep = problem.report(x_safe, H_safe, cvar_safe, obj_safe)
    rep.update({
        "CVaR": cvar_safe, "slope": slope,
        "iters": n, "nvars": nvars_safe, "ncons": ncons_safe,
        "CC_prob": cc_prob, "H": H_safe, "kappa": kappa_safe
    })
    return rep





# =============================================
# Methodology 5: Sample Average Approximation
# =============================================

def methodology_5_saa(problem: BaseProblem, p: float) -> dict[str, Any]:
    """
    Solve the CVaR-CC problem using Sampling Average Approximation

    Parameters
    ----------
    problem : BaseProblem
        Problem instance to solve
    p : float
        CVaR confidence level (e.g., 0.95)

    Returns
    -------
    rep : Dict[str, Any]
        Report dictionary containing solution information, including 
        OptimalSol, ObjVal, VaR, CVaR, and iteration count.
    """
    res = problem.saa_solve(alpha=p)
    out = {
        "fobj": res.get("fobj",""),
        "x1":   res.get("x1",""),
        "x2":   res.get("x2",""),
        "H": res.get("H", ""),
        "CVaR": res.get("CVaR",""),
        "slope": float('nan'),
        "iters": 1,
        "nvars": res.get("nvars", ""),
        "ncons": res.get("ncons", ""),
        "CC_prob": res.get("CC_prob", ""),
        "kappa": res.get("kappa", ""),
        "VaR":  res.get("VaR",""),
        "Status": res.get("Status", ""),
        "MIPGap": res.get("MIPGap", ""),
        "ObjBound": res.get("ObjBound", ""),
    }
    return out



# =============================================
# Distributionally Robust Optimization (DRO)
# =============================================

def DRO_CVaRCC(
    problem: BaseProblem,
    p: float,
    eps_h: float = 1e-6,
    eps_k: float = 1e-6,
    kappa_l: float = 0.0,
    kappa_u: float | None = None,
    unit_slope: bool = True,
    AS: bool = True,
    theta_min: float = 1e-3,
    max_iter: int = 50,
    warm: Any = None,
    logger: bool = True,
    B_max: int = 1000,
    C_max: int = 100,
    probabilities = None    # EN CASO DE QUE LAS PROBABILIDADES NO SEAN UNIFORMES
) -> dict[str, Any]:

    rep = CVaRCC(
        problem=problem,
        p=p,
        eps_h=eps_h,
        eps_k=eps_k,
        kappa_l=kappa_l,
        kappa_u=kappa_u,
        unit_slope=unit_slope,
        AS=AS,
        theta_min=theta_min,
        max_iter=max_iter,
        warm=warm,
        logger=logger
    )

    warm = {"x1": rep["x1"], "x2": rep["x2"]}

    ne = problem.ne if hasattr(problem, "ne") else problem.S if hasattr(problem, "S") else None
    if ne is None:
        raise ValueError("Problem does not have 'ne' or 'S' attribute set. Cannot generate bootstrap sample")

    all_idx_bootstrap_sample = []
    # active_boost_samples = [] # Start with the full set of indices as the first active bootstrap sample
    # boost_probs = [] # Start with uniform probabilities for the first active bootstrap sample
    active_boost_samples = [np.arange(ne)] # Start with the full set of indices as the first active bootstrap sample
    boost_probs = [np.ones(ne)/ne] # Start with uniform probabilities for the first active bootstrap sample
    B, C = 0, 0
    while B <= B_max and C <= C_max:
        # Generate bootstrap sample of scenarios
        np.random.seed(B)
        bootstrap_idx = np.random.choice(ne, size=ne, replace=True, p=probabilities)
        all_idx_bootstrap_sample.append(bootstrap_idx)

        # Evaluate all g(x, xi)
        all_gs = problem.eval_g(warm)
        # Obtain bootstrap sample of g(x, xi)
        bootstrap_gs = all_gs[bootstrap_idx]

        H_B = np.quantile(bootstrap_gs, p, method="inverted_cdf")

        # If the calibration signal is non positive, the solution satisfy the chance constraint for this sample
        if H_B <= 0:
            print(f"Bootstrap sample {B}: H_B = {H_B:.6f} <= 0. MUESTRA DESECHADA.", file=sys.stderr)
            C += 1
        # If the calibration signal is positive, the solution does not satisfy the chance constraint for this sample
        # WE NEED TO SOLVE THE PROBLEM WITH BOTH SAMPLES: THE ORIGINAL AND THE BOOTSTRAP SAMPLE
        else:
            print(f"Bootstrap sample {B}: H_B = {H_B:.6f} > 0. MUESTRA AÑADIDA.", file=sys.stderr)
            C = 0
            active_boost_samples.append(bootstrap_idx)
            boost_probs.append(np.bincount(bootstrap_idx, minlength=ne)/ne)

            rep = CVaRCC(
                problem=problem,
                p=p,
                eps_h=eps_h,
                eps_k=eps_k,
                kappa_l=kappa_l,        # Mantenemos el mismo bracket inferior para no crear infactibilidad
                kappa_u=rep["kappa"],    # ACTUALIZAMOS EL BRACKET SUPERIOR CON EL CVaR DE LA SOLUCIÓN ANTERIOR
                unit_slope=unit_slope,
                AS=AS,
                theta_min=theta_min,
                max_iter=max_iter,
                warm=warm,
                logger=logger,
                active_boost_samples = active_boost_samples, # TODO: AÑADIR ESTO EN EL CVaRCC PARA QUE SE USEN LAS MUESTRAS BOOTSTRAP ACTIVAS
                boost_probs = boost_probs 
            )                     


        # TODO: EJEMPLO
        warm = {"x1": rep["x1"], "x2": rep["x2"]} 
        B += 1


    all_gs_last = problem.eval_g(warm)
    # Probabilidades de cada escenario en cada muestra bootstrap
    pj_b = [np.bincount(all_idx_bootstrap_sample[b], minlength=ne)/ne for b in range(B)]

    H_signals_B = [np.quantile(all_gs_last, p, method="inverted_cdf", weights=pj_b[b]) for b in range(B)]
    print(H_signals_B, file=sys.stderr)

    return {
        "fobj": rep.get("fobj",""),
        "x1":   rep.get("x1",""),
        "x2":   rep.get("x2",""),
        "H": rep.get("H", ""),
        "CVaR": rep.get("CVaR",""),
        "slope": float('nan'),
        "iters": B,
        "nvars": rep.get("nvars", ""),
        "ncons": rep.get("ncons", ""),
        "CC_prob": rep.get("CC_prob", ""),
        "kappa": rep.get("kappa", ""),
        "VaR":  rep.get("VaR",""),
        "Status": rep.get("Status", ""),
        "MIPGap": rep.get("MIPGap", ""),
        "ObjBound": rep.get("ObjBound", ""),
        "H_signals_B": H_signals_B
    }


