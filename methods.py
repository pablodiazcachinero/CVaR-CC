from __future__ import annotations
from typing import Dict, Tuple, Any, List, Iterable
import numpy as np


from problems import BaseProblem, _all_indices
from solvers import VarCvarLPCache
from logger import get_logger, format_dict_values

# =============================================================================
# This part implements the five solution methodologies used in the paper
#
# Methodology:
# 1. UnitSlopeCVaRCC        -> Methodology 1: Damped Unit-Slope
# 2. RegulaFalsiCVaRCC      -> Methodology 2: Safeguard Regula Falsi 
# 3. AS_UnitSlopeCVaRCC     -> Methodology 3: Unit-Slope-AS
# 4. AS_RegulaFalsiCVaRCC   -> Methodology 4: Regula Falsi -AS
# 5. methodology_5_saa      -> Methodology 5: Sample Average Approximation 
#
# =============================================================================

# ==========================
# Methodology 1: Unit-Slope
# ==========================

def UnitSlopeCVaRCC(
        problem: BaseProblem,
        pf0: float,
        eps: float = 1e-6,
        kappa_c: float = 0.0,
        kappa_u: float = None,
        tau: float = 0.1,
        theta_0: float = 1.0,
        theta_min: float = 1e-7,
        max_iter: int = 100,
        warm: Any = None,
        logger: bool = True
    ) -> Dict[str, Any]:
    """
    Solve the CVaR-CC problem using the damped unit-slope acceleration

    Parameters
    ----------
    problem : BaseProblem
        Problem instance to solve.
    pf0 : float
        CVaR confidence level (e.g., 0.95).
    eps : float, optional
        Error tolerance, by default 1e-6
    kappa_l : float, optional
        Current lower bound for kappa., by default 1e-2
    kappa_u : float, optional
        Current upper bound for kappa., by default 1e2
    tau : float, optional
        Damping factor for secant updates, by default 0.1.
    theta_0 : float, optional
        Initial damping, by default 1.0
    theta_min : float, optional
        Minimum damping, by default 1e-4
    max_iter : int, optional
        Maximum number of iterations for the unit-slope method, by default 100.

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
    ValueError
        If damped factor is not in the range (0, 0.5).
    """
    if logger:
        log = get_logger("UnitSlopeCVaRCC", level="INFO")
        log.info(f"Starting UnitSlope for problem {problem.name} with pf0={pf0}, eps={eps}, theta_min={theta_min}, max_iter={max_iter}")

    Omega_all = _all_indices(problem)
    n_all = len(list(Omega_all))
    varlp = VarCvarLPCache(n_all, pf0)

    # Incumbent solution initialization
    snap_c, _, obj_c, g_c, nvars, ncons = problem.SolveMaster(Omega_all, kappa_c, pf0, warm)
    eta_c, cvar_c = varlp.solve(np.asarray(g_c))
    H_kappa_c = np.quantile(g_c, pf0, method="inverted_cdf")

    slope = float('nan')

    # hist: List[float] = [(kappa_l, kappa_u)]
    hist_slope: List[float] = []
    theta = theta_0
    kappa_best, H_kappa_best = kappa_c, H_kappa_c
    kappas = [kappa_best]
    hist = []
    w_best = np.inf
    w_n: list[float] = [w_best]

    for k in range(1, max_iter+1):
        hist.append((kappa_best, H_kappa_best))

        if theta < theta_min:
            break

        kappa_c = kappa_best - theta * H_kappa_best
        kappas.append(kappa_c)

        snap_c, _, obj_c, g_c, nvars, ncons = problem.SolveMaster(Omega_all, kappa_c, pf0, snap_c)
        eta_c, cvar_c = varlp.solve(np.asarray(g_c))
        H_kappa_c = np.quantile(g_c, pf0, method="inverted_cdf")
        slope = theta
        hist_slope.append(slope)

        # Usefull for Regula-Falsi call
        if H_kappa_c > 0:
            kappa_u = kappa_c
        else:
            snap_l = snap_c
            kappa_l = kappa_c

        if logger:
            log.info(f"Iter {k}: kappa={kappa_c:.4f}, H(kappa_c)={H_kappa_c:.4f}, eta_c={eta_c:.4f}, cvar_c={cvar_c:.4f}, slope={slope:.4f}, theta={theta:.4f}")
            log.info(f"         snap={format_dict_values(snap_c)}")
        
        w_n.append(abs(kappas[-1] - kappa_best))
        # If we do not improve the solution, reduce damping factor
        if w_best <= w_n[-1]:
            theta = 0.5 * theta
        # If we improve the sol, update the best kappa and best error
        else:
            kappa_best, H_kappa_best = kappa_c, H_kappa_c
            w_best = w_n[-1]
        
        if abs(H_kappa_c) <= eps:
            cc_prob = np.mean(g_c <= 0)
            rep = problem.report(snap_c, eta_c, cvar_c, obj_c)
            rep.update({"VaR": eta_c, "CVaR": cvar_c, "slope": slope, "iters": k, "call_secant": False, "nvars": nvars, "ncons": ncons, "CC_prob": cc_prob, "H": H_kappa_c})
            return rep, hist_slope, hist

    # REGULA FALSI
    if logger:
        log.info(f"Completed {k} of {max_iter} iters. Min damping reached: {theta < theta_min}. Switching to Regula-Falsi.")
    rep, hist_slope, hist = RegulaFalsiCVaRCC(problem, pf0, eps, kappa_l, kappa_u, tau=tau, max_iter=max_iter, warm=snap_l)
    k2 = rep.get("iters", 0)
    rep.update({"iters": (k, k2)})
    return rep, hist_slope, hist

# ==========================
# Methodology 2: Secant
# ==========================


def RegulaFalsiCVaRCC(
        problem: BaseProblem,
        pf0: float,   
        eps: float = 1e-6,
        kappa_l: float = 0.0,
        kappa_u: float = None,
        H_kappa_l: float = None,
        H_kappa_u: float = None,
        tau: float = 0.1,
        max_iter: int = 100,
        warm: Any = None,
        eta_l: float = None,
        cvar_l: float = None,
        obj_l: float = None,
        logger: bool = True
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
        Damping factor for secant updates, by default 0.1.
    max_iter : int, optional
        Maximum number of iterations, by default 100.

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
    ValueError
        If damped factor is not in the range (0, 0.5).
    """
    if logger:
        log = get_logger("RegulaFalsiCVaRCC", level="INFO")
        log.info(f"Starting RegulaFalsi for problem {problem.name} with pf0={pf0}, eps={eps}, tau={tau}, max_iter={max_iter}")

    if not (0.0 < tau < 0.5):
        raise ValueError("tau must satisfy 0 < tau < 0.5.")
    
    # warm = None 
    Omega_all = _all_indices(problem)
    n_all = len(list(Omega_all))
    varlp = VarCvarLPCache(n_all, pf0)

    if warm is not None:
        snap_l = warm

    if H_kappa_l is None:
        snap_l, _, obj_l, g_l, nvars, ncons = problem.SolveMaster(Omega_all, kappa_l, pf0, warm)
        eta_l, cvar_l = varlp.solve(np.asarray(g_l))
        H_kappa_l = np.quantile(g_l, pf0, method="inverted_cdf")

    # Automatic selection of kappa_u if not provided
    if kappa_u is None:
        kappa_u = - H_kappa_l
        snap_u, _, obj_u, g_u, _, _ = problem.SolveMaster(Omega_all, kappa_u, pf0, warm)
        eta_u, cvar_u = varlp.solve(np.asarray(g_u))
        H_kappa_u = np.quantile(g_u, pf0, method="inverted_cdf")
        while H_kappa_u <= 0:
            kappa_u = kappa_u * 2
            snap_u, _, obj_u, g_u, _, _ = problem.SolveMaster(Omega_all, kappa_u, pf0, snap_u)
            eta_u, cvar_u = varlp.solve(np.asarray(g_u))
            H_kappa_u = np.quantile(g_u, pf0, method="inverted_cdf")
    else:
        if H_kappa_u is None:
            snap_u, _, obj_u, g_u, _, _ = problem.SolveMaster(Omega_all, kappa_u, pf0, warm)
            eta_u, cvar_u = varlp.solve(np.asarray(g_u))
            H_kappa_u = np.quantile(g_u, pf0, method="inverted_cdf")

    if H_kappa_l > 0 or H_kappa_u <= 0:
        raise ValueError("Bounds must satisfy H(kappa_l) <= 0 < H(kappa_u).")
    
    slope = float('nan')
    hist_slope: List[float] = []
    hist = [(kappa_l, H_kappa_l)]

    H_kappa_c = H_kappa_l
    eta_c, cvar_c = eta_l, cvar_l
    snap_c, obj_c = snap_l, obj_l

    for k in range(1, max_iter+1):
        denom = kappa_u - kappa_l

        slope = (H_kappa_u - H_kappa_l) / denom if abs(denom) > 1e-12 else float('nan')
        hist_slope.append(slope)

        kappa_c = kappa_u - H_kappa_u / slope if abs(slope) > 1e-12 else 0.5 * (kappa_l + kappa_u)

        if (
            kappa_c < kappa_l + tau * denom or
            kappa_c > kappa_u - tau * denom
        ):
            kappa_c = 0.5 * (kappa_l + kappa_u)

        snap_c, _, obj_c, g_c, nvars, ncons = problem.SolveMaster(Omega_all, kappa_c, pf0, snap_l)
        eta_c, cvar_c = varlp.solve(np.asarray(g_c))
        H_kappa_c = np.quantile(g_c, pf0, method="inverted_cdf")
        hist.append((kappa_c, H_kappa_c))

        if logger:
            log.info(f"Iter {k}: kappa={kappa_c:.3f}, H(kappa_c)={H_kappa_c:.3f}, eta_c={eta_c:.3f}, cvar_c={cvar_c:.3f}, slope={slope:.3f}")
            # log.info(f"         snap={format_dict_values(snap_c)}")

        if H_kappa_c > 0:
            kappa_u = kappa_c
            H_kappa_u = H_kappa_c
        else:
            kappa_l = kappa_c
            H_kappa_l = H_kappa_c

        if abs(H_kappa_c) <= eps:
            break
    
    cc_prob = np.mean(g_c <= 0)
    rep = problem.report(snap_c, eta_c, cvar_c, obj_c)
    rep.update({"VaR": eta_c, "CVaR": cvar_c, "slope": slope, "iters": k, "call_secant": True, "nvars": nvars, "ncons": ncons, "CC_prob": cc_prob, "H": H_kappa_c})
    return rep, hist_slope, hist

# ========================================================
# ActiveSetInnerLoop: Active-Set Inner Loop for Fixed 𝜅
# ========================================================

def ActiveSetInnerLoop(
        problem: BaseProblem, 
        alpha: float, 
        kappa: float,
        Omega_init: Iterable[int], 
        warm_init: Dict[str, Any],
        max_inner: int,
        delta: float = 1e-6,
    ) -> Tuple[Dict[str, Any], float, float, set, int, np.ndarray, float]:
    
    Omega = set(Omega_init)
    warm  = dict(warm_init)
    it = 0
    while True:
        it += 1
        snapshot, eta_k, obj_k, gvals, nvars, ncons = problem.SolveMaster(Omega, kappa, alpha, warm)
        eta_check, cvar_check = VarCvarLPCache(len(gvals), alpha).solve(gvals)
        H_check = np.quantile(gvals, alpha, method="inverted_cdf")
        new_idx = set(np.where(gvals >= H_check - delta)[0])
        prev_len = len(Omega)
        Omega.update(new_idx)
        warm = snapshot
        # TODO: Choose one of the following stopping criteria:
        if len(Omega) == prev_len or it >= max_inner:
        # if (cvar_check <= kappa and len(Omega) == prev_len) or it >= max_inner:
        # if cvar_check <= kappa or len(Omega) == prev_len or it >= max_inner:
        # if cvar_check <= kappa or it >= max_inner:
            return snapshot, eta_check, obj_k, Omega, it, gvals, cvar_check, nvars, ncons
        

# ==============================
# Methodology 3: Unit-Slope-AS
# ==============================

def AS_UnitSlopeCVaRCC(
        problem: BaseProblem,
        pf0: float,
        eps: float = 1e-6,
        kappa_c: float = 0.0,
        kappa_u: float = None,
        tau: float = 0.1,
        theta_0: float = 1.0,
        theta_min: float = 1e-7,
        max_iter: int = 100,
        logger: bool = True,
    ) -> Dict[str, Any]:
    """
    Solve the CVaR-CC problem using damped unit-slope acceleration with active-set

    Parameters
    ----------
    problem : BaseProblem
        Problem instance to solve.
    pf0 : float
        CVaR confidence level (e.g., 0.95).
    eps : float, optional
        Error tolerance, by default 1e-6
    kappa_l : float, optional
        Current lower bound for kappa., by default 1e-2
    kappa_u : float, optional
        Current upper bound for kappa., by default 1e2
    tau : float, optional
        Damping factor for secant updates, by default 0.1.
    theta_0 : float, optional
        Initial damping, by default 1.0
    theta_min : float, optional
        Minimum damping, by default 1e-4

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
    ValueError
        If damped factor is not in the range (0, 0.5).
    """
    if logger:
        log = get_logger("AS_UnitSlopeCVaRCC", level="INFO")
        log.info(f"Start AS UnitSlope for problem {problem.name} with pf0={pf0}, eps={eps}, theta_min={theta_min}, max_iter={max_iter}")

    max_inner = 50

    warm = problem.deterministic_avg()
    g0 = problem.eval_g(warm)
    eta0, _ = VarCvarLPCache(len(g0), pf0).solve(g0)
    Omega = set(np.where(g0 >= eta0 - eps)[0])
    
    # Evaluate lower bound
    snap_c, eta_c, obj_c, Omega, _, g_c, cvar_c, nvars, ncons = ActiveSetInnerLoop(
        problem, pf0, kappa_c, Omega, warm, max_inner
    )
    H_kappa_c = np.quantile(g_c, pf0, method="inverted_cdf")

    slope = float("nan")

    hist_slope: List[float] = []
    theta = theta_0
    kappa_best, H_kappa_best = kappa_c, H_kappa_c
    kappas = [kappa_best]
    hist = []
    w_best = np.inf
    w_n: list[float] = [w_best]
    
    for k in range(1, max_iter + 1):
        hist.append((kappa_best, H_kappa_best))

        if theta < theta_min:
            break
    
        kappa_c = kappa_best - theta * H_kappa_best
        kappas.append(kappa_c)
        
        snap_c, eta_c, obj_c, Omega, _, g_c, cvar_c, nvars, ncons = ActiveSetInnerLoop(
            problem, pf0, kappa_c, Omega, snap_c, max_inner
        )
        H_kappa_c = np.quantile(g_c, pf0, method="inverted_cdf")
        slope = theta
        hist_slope.append(slope)

        # Useful in case we call Regula-Falsi
        if H_kappa_c > 0:
            kappa_u = kappa_c

        else:
            kappa_l = kappa_c

        if logger:
            log.info(f"Iter {k}: kappa={kappa_c:.3f}, H(kappa_c)={H_kappa_c:.3f}, eta_c={eta_c:.3f}, cvar_c={cvar_c:.3f}, slope={slope:.3f}, theta={theta:.3f}")
            # log.info(f"         snap={format_dict_values(snap_c)}")

        w_n.append(abs(kappas[-1] - kappa_best))
        # If we do not improve the solution, reduce damping factor
        if w_best <= w_n[-1]:
            theta = 0.5 * theta
        # If we improve the sol, update the best kappa and best error
        else:
            kappa_best, H_kappa_best = kappa_c, H_kappa_c
            w_best = w_n[-1]

        if abs(H_kappa_c) <= eps:
            cc_prob = np.mean(g_c <= 0)
            rep = problem.report(snap_c, eta_c, cvar_c, obj_c)
            rep.update({"VaR": eta_c, "CVaR": cvar_c, "slope": slope, "iters": k, "call_secant": False, "nvars": nvars, "ncons": ncons, "CC_prob": cc_prob, "H": H_kappa_c})
            return rep, hist_slope, hist
    
    if logger:
        log.info(f"Completed {k} of {max_iter} iters. Min damping reached: {theta < theta_min}. Switching to Regula-Falsi.")
    rep, hist_slope, hist = AS_RegulaFalsiCVaRCC(problem, pf0, eps, kappa_l, kappa_u, tau, max_iter=max_iter, warm=snap_c)
    k2 = rep.get("iters", 0)
    rep.update({"iters": (k, k2)})
    return rep, hist_slope, hist


# ==============================
# Methodology 4: Secant-AS
# ==============================

def AS_RegulaFalsiCVaRCC(
        problem: BaseProblem, 
        pf0: float,
        eps: float = 1e-6,
        kappa_l: float = 0.0,
        kappa_u: float = None,
        tau: float = 0.1,
        max_iter: int = 100,
        warm: Any = None,
        logger: bool = True
    ) -> Dict[str, Any]:
    """
    Safeguard secant CVaR-CC method using active set. 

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
        Damping factor for secant updates, by default 0.1.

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
    ValueError
        If damped factor is not in the range (0, 0.5).
    """
    if logger:
        log = get_logger("AS_RegulaFalsiCVaRCC", level="INFO")
        log.info(f"Start AS RegulaFalsi for problem {problem.name} with pf0={pf0}, eps={eps}, tau={tau}, max_iter={max_iter}")

    if not (0.0 < tau < 0.5):
        raise ValueError("tau must satisfy 0 < tau < 0.5.")
    
    max_inner = 50
    eps_div = 1e-12

    if warm is None:
        warm = problem.deterministic_avg()
    g0 = problem.eval_g(warm)
    eta0, _ = VarCvarLPCache(len(g0), pf0).solve(g0)
    Omega = set(np.where(g0 >= eta0 - eps)[0])


    # Evaluate lower bound
    snap_l, eta_l, obj_l, Omega, _, g_l, cvar_l, nvars, ncons = ActiveSetInnerLoop(
        problem, pf0, kappa_l, Omega, warm, max_inner
    )
    H_kappa_l = np.quantile(g_l, pf0, method="inverted_cdf")
    # Automatic selection of kappa_u if not provided
    if kappa_u is None:
        kappa_u = - eta_l
        snap_u, eta_u, obj_u, Omega, _, g_u, cvar_u, _, _ = ActiveSetInnerLoop(
            problem, pf0, kappa_u, Omega, snap_l, max_inner
        )
        H_kappa_u = np.quantile(g_u, pf0, method="inverted_cdf")
        while H_kappa_u <= 0:
            kappa_u = kappa_u * 2
            snap_u, eta_u, obj_u, Omega, _, g_u, cvar_u, _, _ = ActiveSetInnerLoop(
                problem, pf0, kappa_u, Omega, snap_l, max_inner
            )
            H_kappa_u = np.quantile(g_u, pf0, method="inverted_cdf")
    else:
        snap_u, eta_u, obj_u, Omega, _, g_u, cvar_u, _, _ = ActiveSetInnerLoop(
            problem, pf0, kappa_u, Omega, snap_l, max_inner
        )
        H_kappa_u = np.quantile(g_u, pf0, method="inverted_cdf")

    if H_kappa_l > 0 or H_kappa_u <= 0:
        raise ValueError("Bounds must satisfy H(kappa_l) <= 0 < H(kappa_u).")
    
    slope = float("nan")

    hist_slope: List[float] = []
    hist = [(kappa_l, H_kappa_l)]

    H_kappa_c = H_kappa_l
    eta_c, cvar_c = eta_l, cvar_l
    snap_c, obj_c = snap_l, obj_l

    for k in range(1, max_iter+1):
        denom = kappa_u - kappa_l

        slope = (H_kappa_u - H_kappa_l) / denom if abs(denom) > eps_div else float("nan")
        hist_slope.append(slope)

        kappa_c = kappa_u - H_kappa_u / slope if abs(slope) > 1e-12 else 0.5 * (kappa_l + kappa_u)

        if (
            kappa_c < kappa_l + tau * denom or
            kappa_c > kappa_u - tau * denom
        ):
            kappa_c = 0.5 * (kappa_l + kappa_u)

        snap_c, eta_c, obj_c, Omega, _, g_c, cvar_c, nvars, ncons = ActiveSetInnerLoop(
            problem, pf0, kappa_c, Omega, warm, max_inner
        )
        H_kappa_c = np.quantile(g_c, pf0, method="inverted_cdf")
        hist.append((kappa_c, H_kappa_c))

        if logger:
            log.info(f"Iter {k}: kappa={kappa_c:.3f}, H(kappa_c)={H_kappa_c:.3f}, eta_c={eta_c:.3f}, cvar_c={cvar_c:.3f}, slope={slope:.3f}")
            # log.info(f"         snap={format_dict_values(snap_c)}")

        if H_kappa_c > 0:
            kappa_u = kappa_c
            H_kappa_u = H_kappa_c
        else:
            kappa_l = kappa_c
            H_kappa_l = H_kappa_c
        
        if abs(H_kappa_c) <= eps:
            break
    
    cc_prob = np.mean(g_c <= 0)
    rep = problem.report(snap_c, eta_c, cvar_c, obj_c)
    rep.update({"VaR": eta_c, "CVaR": cvar_c, "slope": slope, "iters": k, "call_secant": True,"nvars": nvars, "ncons": ncons, "CC_prob": cc_prob, "H": H_kappa_c})
    return rep, hist_slope, hist


# =============================================
# Methodology 5: Sample Average Approximation
# =============================================

def methodology_5_saa(problem: BaseProblem, pf0: float) -> Dict[str, Any]:
    """
    Solve the CVaR-CC problem using Sampling Average Approximation

    Parameters
    ----------
    problem : BaseProblem
        Problem instance to solve
    pf0 : float
        CVaR confidence level (e.g., 0.95)

    Returns
    -------
    rep : Dict[str, Any]
        Report dictionary containing solution information, including 
        OptimalSol, ObjVal, VaR, CVaR, and iteration count.
    """
    res = problem.saa_solve(alpha=pf0)
    out = {
        "fobj": res.get("fobj",""),
        "x1":   res.get("x1",""),
        "x2":   res.get("x2",""),
        "VaR":  res.get("VaR",""),
        "CVaR": res.get("CVaR",""),
        "slope": float('nan'),
        "iters": 1,
        "call_secant": False,
        "nvars": res.get("nvars", ""),
        "ncons": res.get("ncons", ""),
        "CC_prob": res.get("CC_prob", ""),
        "H": res.get("H", "")
    }
    return out



