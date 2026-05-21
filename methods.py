from __future__ import annotations
from typing import Dict, Tuple, Any, List, Iterable
import numpy as np


from .problems import BaseProblem, VarCvarLPCache, _all_indices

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

def H(kappa: float) -> float:
    ...

def SecantCVaRCC(problem: BaseProblem, pf0: float) -> Dict[str, Any]:
    eps = 1e-6  # Tolerance
    tau = 0.5   # Damping factor for secant updates TODO: this can be tuned
    
    # Bounds for kappa to prevent divergence
    k_l = -1e5
    k_u = 1e5  

    # Ensure bounds satisfy the condition
    if H(k_l) > 0 or H(k_u) <= 0:
        raise ValueError("Bounds k_lo and k_hi do not satisfy H(k_lo) > 0 and H(k_hi) <= 0")

    # TODO: IMPLEMENT
    # x_safe = OBTAIN_X_USING_K_l 

    w_n = k_u - k_l

    while w_n > eps:

        if H(k_l) != H(k_u):
            # Secant update with damping
            k_c = k_u - H(k_u) * (k_u - k_l) / (H(k_u) - H(k_l))  
        else:
            k_c = (k_l + k_u) / 2.0 

        if k_c < k_l + tau * w_n or k_c > k_u - tau * w_n:
            k_c = (k_l + k_u) / 2.0

        # TODO: Ver como resolver esto bien
        # snap_prev, _, obj_prev, g_prev = problem.SolveMaster(Omega_all, k_prev, pf0, warm)
        # eta_prev, cvar_prev = varlp.solve(np.asarray(g_prev))

        if H(k_c) > 0:
            k_u = k_c
        else:
            k_l = k_c
            x_safe = H(k_c)

    return x_safe

    ## PREVIOUS CODE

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



