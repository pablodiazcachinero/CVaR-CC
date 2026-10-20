from __future__ import annotations

from collections.abc import Iterable
from typing import Any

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

# ================================
# Checks: BisectionCVaRCC
# ================================


def BisectionCVaRCC(
    problem: BaseProblem,
    p: float,
    eps_h: float = 1e-6,
    eps_k: float = 1e-6,
    kappa_l: float = 0.0,
    kappa_u: float | None = None,
    max_iter: int = 50,
    warm: Any = None,
    logger: bool = True,
) -> dict[str, Any]:
    if logger:
        log = get_logger("BisectionCVaRCC", level="INFO")
        log.info(f"Starting BisectionCVaRCC for problem {problem.name} with p={p}, eps_h={eps_h}, eps_k={eps_k}, max_iter={max_iter}")

    # Fix scenarios used (ALL)
    Omega_all = _all_indices(problem)
    n_all = len(list(Omega_all))
    varlp = VarCvarLPCache(n_all, p)

    # Solve for lower bound
    x_kappa_l, _, obj_l, g_l, nvars_l, ncons_l = problem.SolveMaster(Omega_all, kappa_l, p, warm=warm)
    eta_l, cvar_l = varlp.solve(np.asarray(g_l))
    H_l = np.quantile(g_l, p, method="inverted_cdf")
    
    # Solve for upper bound
    x_kappa_u, _, obj_u, g_u, nvars_u, ncons_u = problem.SolveMaster(Omega_all, kappa_u, p, warm=x_kappa_l)
    eta_u, cvar_u = varlp.solve(np.asarray(g_u))
    H_u = np.quantile(g_u, p, method="inverted_cdf")

    if logger:
        log.info("Initial bracket:")
        log.info(f"    kappa_l={kappa_l:.7f}, H(kappa_l)={H_l:.7f}, eta_l={eta_l:.4f}, cvar_l={cvar_l:.4f}")
        log.info(f"    kappa_u={kappa_u:.7f}, H(kappa_u)={H_u:.7f}, eta_u={eta_u:.4f}, cvar_u={cvar_u:.4f}")

    if H_l > 0 or H_u <= 0:
        raise ValueError(f"Bounds must satisfy H(kappa_l) <= 0 < H(kappa_u). H_l = {H_l}, H_u = {H_u}")
    
    # Update safe incumbent
    x_safe, kappa_safe, H_safe = x_kappa_l, kappa_l, H_l
    eta_safe, cvar_safe, g_safe = eta_l, cvar_l, g_l

    if abs(H_l) <= eps_h:
        cc_prob = np.mean(g_l <= 0)
        rep = problem.report(x_kappa_l, eta_l, cvar_l, obj_l)
        rep.update({
            "VaR": eta_l, "CVaR": cvar_l, "slope": float('nan'),
            "iters": 0, "call_secant": False, "nvars": nvars_l,
            "ncons": ncons_l, "CC_prob": cc_prob, "H": H_l,
            "kappa": kappa_l
        })
        return rep
    
    n = 0
    # Use to warm-start
    x_kappa_c = x_kappa_l
    while kappa_u - kappa_l > eps_k and n < max_iter:
        n += 1

        kappa_c = 0.5 * (kappa_l + kappa_u)
        x_kappa_c, _, obj_c, g_c, nvars_c, ncons_c = problem.SolveMaster(Omega_all, kappa_c, p, warm=x_kappa_c)
        eta_c, cvar_c = varlp.solve(np.asarray(g_c))
        H_c = np.quantile(g_c, p, method="inverted_cdf")

        if logger:
            log.info("-"*50)
            log.info(f"Iter {n}: w_n: {kappa_u - kappa_l:.6f}")
            log.info(f"    kappa_l={kappa_l:.7f}, H(kappa_l)={H_l:.7f}, eta_l={eta_l:.4f}, cvar_l={cvar_l:.4f}")
            log.info(f"    kappa_u={kappa_u:.7f}, H(kappa_u)={H_u:.7f}, eta_u={eta_u:.4f}, cvar_u={cvar_u:.4f}")
            log.info(f"    kappa_c={kappa_c:.7f}, H(kappa_c)={H_c:.7f}, eta_c={eta_c:.4f}, cvar_c={cvar_c:.4f}")
    
        if H_c <= 0:
            kappa_l, H_l = kappa_c, H_c
            x_safe, kappa_safe, H_safe = x_kappa_c, kappa_c, H_c
            obj_safe = obj_c
            nvars_safe, ncons_safe = nvars_c, ncons_c
            eta_safe, cvar_safe, g_safe = eta_c, cvar_c, g_c
            if abs(H_c) <= eps_h:
                break

        else:
            kappa_u, H_u = kappa_c, H_c
        
    # Report solution
    cc_prob = np.mean(g_safe <= 0)
    rep = problem.report(x_safe, eta_safe, cvar_safe, obj_safe)
    rep.update({
        "VaR": eta_safe, "CVaR": cvar_safe, "slope": float('nan'),
        "iters": n, "call_secant": False, "nvars": nvars_safe,
        "ncons": ncons_safe, "CC_prob": cc_prob, "H": H_safe,
        "kappa": kappa_safe
    })
    return rep

# ======================================
# Checks: DampedUnitSlopeCVaRCC
# ======================================

def DampedUnitSlopeCVaRCC(
    problem: BaseProblem,
    p: float,
    eps_h: float = 1e-6,
    eps_k: float = 1e-6,
    kappa_l: float = 0.0,
    kappa_u: float | None = None,
    theta_min: float = 1e-3,
    max_iter: int = 50,
    warm: Any = None,
    logger: bool = True,
) -> dict[str, Any]:
    if logger:
        log = get_logger("DampedUnitSlopeCVaRCC", level="INFO")
        log.info(f"Starting DampedUnitSlopeCVaRCC for problem {problem.name} with p={p}, eps_h={eps_h}, eps_k={eps_k}, max_iter={max_iter}")

    # Fix scenarios used (ALL)
    Omega_all = _all_indices(problem)
    n_all = len(list(Omega_all))
    varlp = VarCvarLPCache(n_all, p)

    # Solve for lower bound
    x_kappa_l, _, obj_l, g_l, nvars_l, ncons_l = problem.SolveMaster(Omega_all, kappa_l, p, warm=warm)
    eta_l, cvar_l = varlp.solve(np.asarray(g_l))
    H_l = np.quantile(g_l, p, method="inverted_cdf")
    
    # Solve for upper bound
    x_kappa_u, _, obj_u, g_u, nvars_u, ncons_u = problem.SolveMaster(Omega_all, kappa_u, p, warm=x_kappa_l)
    eta_u, cvar_u = varlp.solve(np.asarray(g_u))
    H_u = np.quantile(g_u, p, method="inverted_cdf")

    if logger:
        log.info("Initial bracket:")
        log.info(f"    kappa_l={kappa_l:.7f}, H(kappa_l)={H_l:.7f}, eta_l={eta_l:.4f}, cvar_l={cvar_l:.4f}")
        log.info(f"    kappa_u={kappa_u:.7f}, H(kappa_u)={H_u:.7f}, eta_u={eta_u:.4f}, cvar_u={cvar_u:.4f}")

    if H_l > 0 or H_u <= 0:
        raise ValueError(f"Bounds must satisfy H(kappa_l) <= 0 < H(kappa_u). H_l = {H_l}, H_u = {H_u}")
    
    # Update safe incumbent
    x_safe, kappa_safe, H_safe = x_kappa_l, kappa_l, H_l
    eta_safe, cvar_safe, g_safe = eta_l, cvar_l, g_l

    if abs(H_l) <= eps_h:
        cc_prob = np.mean(g_l <= 0)
        rep = problem.report(x_kappa_l, eta_l, cvar_l, obj_l)
        rep.update({
            "VaR": eta_l, "CVaR": cvar_l, "slope": float('nan'),
            "iters": 0, "call_secant": False, "nvars": nvars_l,
            "ncons": ncons_l, "CC_prob": cc_prob, "H": H_l,
            "kappa": kappa_l
        })
        return rep
    
    n = 0
    # Use to warm-start
    x_kappa_c, kappa_c, H_C = x_kappa_l, kappa_l, H_l
    # Theta arrays [1, 1/2, 1/4, ..., theta_min]
    theta_arrays = np.array([1.0 * (0.5 ** i) for i in range(int(np.floor(np.log2(1/theta_min))) + 1)])
    while kappa_u - kappa_l > eps_k and n < max_iter:
        n += 1

        w_old = kappa_u - kappa_l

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
            return BisectionCVaRCC(
                problem, p, eps_h, eps_k, kappa_l, kappa_u, max_iter - n, warm=x_safe, logger=logger
            )
        
        # First value that is inside the bracket
        idx = inside.argmax()
        slope = theta_arrays[idx]
        kappa_trial = kappa_trial_list[idx]  

        x_kappa_trial, _, obj_trial, g_trial, nvars_trial, ncons_trial = problem.SolveMaster(Omega_all, kappa_trial, p, warm=x_kappa_c)
        eta_trial, cvar_trial = varlp.solve(np.asarray(g_trial))
        H_trial = np.quantile(g_trial, p, method="inverted_cdf")
        
        if logger:
            log.info("-"*50)
            log.info(f"Iter {n}: w_n: {kappa_u - kappa_l:.6f}, theta: {slope:.6f}")
            log.info(f"         kappa_l={kappa_l:.7f}, H(kappa_l)={H_l:.7f}, eta_l={eta_l:.4f}, cvar_l={cvar_l:.4f}")
            log.info(f"         kappa_u={kappa_u:.7f}, H(kappa_u)={H_u:.7f}, eta_u={eta_u:.4f}, cvar_u={cvar_u:.4f}")
            log.info(f"         kappa_t={kappa_trial:.7f}, H(kappa_t)={H_trial:.7f}, eta_t={eta_trial:.4f}, cvar_t={cvar_trial:.4f}")


        if H_trial <= 0:
            kappa_l, H_l = kappa_trial, H_trial
            x_safe, kappa_safe, H_safe = x_kappa_trial, kappa_trial, H_trial
            obj_safe = obj_trial
            nvars_safe, ncons_safe = nvars_trial, ncons_trial
            eta_safe, cvar_safe, g_safe = eta_trial, cvar_trial, g_trial

            if abs(H_trial) <= eps_h:
                cc_prob = np.mean(g_safe <= 0)
                rep = problem.report(x_safe, eta_safe, cvar_safe, obj_safe)
                rep.update({
                    "VaR": eta_safe, "CVaR": cvar_safe, "slope": slope,
                    "iters": n, "call_secant": False, "nvars": nvars_safe,
                    "ncons": ncons_safe, "CC_prob": cc_prob, "H": H_safe,
                    "kappa": kappa_safe
                })
                return rep
        else:
            kappa_u, H_u = kappa_trial, H_trial

        if kappa_u - kappa_l >= w_old:
            if logger:
                log.info(f"Iter {n}: No progress in bracket width. Switching to BisectionCVaRCC.")
            return BisectionCVaRCC(
                problem, p, eps_h, eps_k, kappa_l, kappa_u, max_iter - n, warm=x_safe, logger=logger
            )
        
        kappa_c, H_C = kappa_trial, H_trial
    
    if kappa_u - kappa_l <= eps_k:
        cc_prob = np.mean(g_safe <= 0)
        rep = problem.report(x_safe, eta_safe, cvar_safe, obj_safe)
        rep.update({
            "VaR": eta_safe, "CVaR": cvar_safe, "slope": slope,
            "iters": n, "call_secant": False, "nvars": nvars_safe,
            "ncons": ncons_safe, "CC_prob": cc_prob, "H": H_safe,
            "kappa": kappa_safe
        })
        return rep
    else:
        if logger:
                log.info("Max Iter reached: No bracket condition satisfied. Switching to BisectionCVaRCC.")
                log.info(f"     No bracket condition satisfied: kappa_u-kappa_l = {kappa_u - kappa_l}, eps_k = {eps_k}")
                log.info("     Switching to BisectionCVaRCC")

        return BisectionCVaRCC(
                problem, p, eps_h, eps_k, kappa_l, kappa_u, max_iter - n, warm=x_safe, logger=logger
            )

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
    
    
    cvar_tol = 1e-6

    # Apply active set method
    r = 0
    while r < max_iter:
        r += 1
        if log is not None: 
            log.info(f"AS-Iter {r}: Active scen {len(list(Omega))} of {ne_problem} scenarios.")
        # g_r is the losses over the full scenario set
        warm, _, obj_r, g_r, nvars_r, ncons_r = problem.SolveMaster(Omega, kappa, p, warm=warm)
        g_r = np.asarray(g_r, dtype=float)
        
        eta_r, cvar_r = VarCvarLPCache(ne_problem, p).solve(g_r)
        H_r = np.quantile(g_r, p, method="inverted_cdf")

        if log is not None: 
            log.info(f"AS-Iter {r}:  CVaR = {cvar_r}, kappa = {kappa}.")
        if cvar_r <= kappa:
            if log is not None:
                log.info("         full-CVaR optimality reached.")
            return warm, H_r, obj_r, Omega, r, g_r, cvar_r, nvars_r, ncons_r
        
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



