from __future__ import annotations
from typing import Dict, Tuple, Any, List, Iterable
import numpy as np
from dataclasses import dataclass


from problems import BaseProblem, _all_indices
from solvers import VarCvarLPCache

# ====================
# Auxiliar functions
# ====================

def H(problem: BaseProblem, kappa: float, pf0: float, omega) -> float:
    """
    Calibration signal equation (7) in the paper. 
    
    H(kappa) = q_p^S(x_kappa),

    where q_p^S(x_kappa) is the empirical p-quantile of the distribution of g(x_kappa, xi).
    """

    x_kappa = problem.SolveMaster(omega, kappa, pf0, warm=None)[0]

    return np.quantile(problem.eval_g(x_kappa), pf0, method="higher")

# =============================================================================
# This part implements the five solution methodologies used in the paper
#
# Methodology:
# 1. UnitSlopeCVaRCC             -> Methodology 1: Unit-Slope
# 2. SecantCVaRCC                -> Methodology 2: Safeguard Secant 
# 3. OuterRootFinding_UnitSlope  -> Methodology 3: Unit-Slope-AS
# 4. OuterRootFinding_Secant     -> Methodology 4: Secant-AS
# 5. methodology_5_saa           -> Methodology 5: Sample Average Approximation 
#
# =============================================================================

# ==========================
# Methodology 1: Unit-Slope TODO: ACTUALIZAR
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


def SecantCVaRCC(
        problem: BaseProblem,
        pf0: float,   
        eps: float = 1e-6,
        kappa_l: float = 1e-2,
        kappa_u: float = 1e2, 
        tau: float = 0.5,   
    ) -> Dict[str, Any]:
    """
    Safeguard secant CVaR-CC method (Algorithm 1 in the paper). 

    Parameters
    ----------
    problem : BaseProblem
        Problem instance to solve.
    pf0 : float
        CVaR confidence level (e.g., 0.95).
    eps : float, optional
        Tolerance for convergence, by default 1e-6.
    kappa_l : float, optional
        Initial lower bound for kappa, by default -1e5.
    kappa_u : float, optional
        Initial upper bound for kappa, by default 1e5.
    tau : float, optional
        Damping factor for secant updates, by default 0.5.

    Returns
    -------
    rep : Dict[str, Any]
        Report dictionary containing solution information, including 
        OptimalSol, ObjVal, VaR, CVaR, and iteration count.

    Raises
    ------
    ValueError
        If the initial bounds kappa_l and kappa_u do not satisfy the conditions 
        H(kappa_l) > 0 and H(kappa_u) <= 0.
    """
    warm = None 
    Omega_all = _all_indices(problem)
    n_all = len(list(Omega_all))
    varlp = VarCvarLPCache(n_all, pf0)

    # Ensure bounds satisfy the condition
    H_kappa_l = H(problem, kappa_l, pf0, Omega_all)
    H_kappa_u = H(problem, kappa_u, pf0, Omega_all)
    if H_kappa_l > 0 or H_kappa_u <= 0:
        raise ValueError("Bounds k_lo and k_hi do not satisfy H(k_lo) > 0 and H(k_hi) <= 0")

    # x_safe = problem.x_kappa(kappa_l, pf0, Omega_all, warm=None, xref=None)   # Initialize with the safe solution at kappa_l
    x_safe, _, obj_c, g_c = problem.SolveMaster(Omega_all, kappa_l, pf0, warm)

    w_n = kappa_u - kappa_l
    iters = 0

    while w_n > eps:# and iters < 100:
        if H_kappa_l != H_kappa_u:
            # Secant update with damping
            kappa_c = kappa_u - H_kappa_u * (kappa_l) / (H_kappa_u - H_kappa_l)  
        else:
            kappa_c = (kappa_l + kappa_u) / 2.0 

        if kappa_c < kappa_l + tau * w_n or kappa_c > kappa_u - tau * w_n:
            kappa_c = (kappa_l + kappa_u) / 2.0

        snap_c, _, obj_c, g_c = problem.SolveMaster(Omega_all, kappa_c, pf0, warm)
        H_kappa_c = np.quantile(g_c, pf0, method="higher") # Obtain the quantile for current solution
        # H_kappa_c = H(problem, kappa_c, pf0, Omega_all)

        eta_c, cvar_c = varlp.solve(np.asarray(g_c))


        if H_kappa_c > 0:
            kappa_u = kappa_c
            H_kappa_u = H_kappa_c

        else:
            x_safe = snap_c  # Update the safe solution with the current snapshot if H(kappa_c) <= 0
            kappa_l = kappa_c
            H_kappa_l = H_kappa_c  # Update H(kappa_l) for the next iteration

        iters += 1
        w_n = kappa_u - kappa_l

    rep = problem.report(x_safe, eta_c, cvar_c, obj_c)
    rep.update({"VaR": eta_c, "CVaR": cvar_c, "iters": iters})
    return rep

# ========================================================
# ActiveSetInnerLoop: Active-Set Inner Loop for Fixed 𝜅 TODO: ACTUALIZAR
# ========================================================

def ActiveSetInnerLoop(
        problem: BaseProblem, alpha: float, kappa: float,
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
        eta_hist.append(eta_k)
        kappa_hist.append(kappa_try)
        if k >= 2 and abs(kappa_hist[-1]-kappa_hist[-2]) > 1e-12:
            slope = (eta_hist[-1]-eta_hist[-2])/(kappa_hist[-1]-kappa_hist[-2])
        if abs(eta_k) <= eps:
            break

    rep = problem.report(warm, eta_k, CVaR, obj_k)
    rep.update({"VaR": eta_k, "CVaR": CVaR, "slope": slope, "iters": k})
    return rep

# ==============================
# Methodology 4: Secant-AS TODO: ACTUALIZAR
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
# Methodology 5: Sample Average Approximation TODO: ACTUALIZAR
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



