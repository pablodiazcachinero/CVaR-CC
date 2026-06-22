from __future__ import annotations
from typing import Dict, Tuple, Any, List, Iterable
import numpy as np
import pyomo.environ as pyo


from problems import BaseProblem, _all_indices
from solvers import VarCvarLPCache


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
# Methodology 1: Unit-Slope
# ==========================

# def UnitSlopeCVaRCC(
#         problem: BaseProblem,
#         pf0: float,
#         eps: float = 1e-6,
#         kappa_l: float = 0.0,
#         kappa_u: float = None,
#         tau: float = 0.1,
#         theta_0: float = 1.0,
#         theta_min: float = 1e-7,
#         max_iter: int = 100,
#     ) -> Dict[str, Any]:
#     """
#     Solve the CVaR-CC problem using the damped unit-slope acceleration

#     Parameters
#     ----------
#     problem : BaseProblem
#         Problem instance to solve.
#     pf0 : float
#         CVaR confidence level (e.g., 0.95).
#     eps : float, optional
#         Error tolerance, by default 1e-6
#     kappa_l : float, optional
#         Current lower bound for kappa., by default 1e-2
#     kappa_u : float, optional
#         Current upper bound for kappa., by default 1e2
#     tau : float, optional
#         Damping factor for secant updates, by default 0.1.
#     theta_0 : float, optional
#         Initial damping, by default 1.0
#     theta_min : float, optional
#         Minimum damping, by default 1e-4
#     max_iter : int, optional
#         Maximum number of iterations for the unit-slope method, by default 100.

#     Returns
#     -------
#     rep : Dict[str, Any]
#         Report dictionary containing solution information, including 
#         OptimalSol, ObjVal, VaR, CVaR, and iteration count.

#     Raises
#     ------
#     ValueError
#         If the initial bounds kappa_l and kappa_u do not satisfy the conditions 
#         H(kappa_l) > 0 and H(kappa_u) <= 0.
#     ValueError
#         If damped factor is not in the range (0, 0.5).
#     """

#     warm = None
#     Omega_all = _all_indices(problem)
#     n_all = len(list(Omega_all))
#     varlp = VarCvarLPCache(n_all, pf0)

#     # Incumbent solution initialization
#     snap_l, _, obj_l, g_l, m = problem.SolveMaster(Omega_all, kappa_l, pf0, warm)
#     eta_l, cvar_l = varlp.solve(np.asarray(g_l))
#     H_kappa_l = np.quantile(g_l, pf0, method="higher")
    
#     # Automatic selection of kappa_u if not provided
#     if kappa_u is None:
#         kappa_u = - eta_l
#         snap_u, _, obj_u, g_u, _ = problem.SolveMaster(Omega_all, kappa_u, pf0, warm)
#         eta_u, cvar_u = varlp.solve(np.asarray(g_u))
#         H_kappa_u = np.quantile(g_u, pf0, method="higher")
#         while H_kappa_u <= 0:
#             kappa_u = kappa_u * 2
#             snap_u, _, obj_u, g_u, _ = problem.SolveMaster(Omega_all, kappa_u, pf0, snap_u)
#             eta_u, cvar_u = varlp.solve(np.asarray(g_u))
#             H_kappa_u = np.quantile(g_u, pf0, method="higher")
#     else:
#         snap_u, _, obj_u, g_u, _ = problem.SolveMaster(Omega_all, kappa_u, pf0, warm)
#         eta_u, cvar_u = varlp.solve(np.asarray(g_u))
#         H_kappa_u = np.quantile(g_u, pf0, method="higher")

#     if H_kappa_l > 0 or H_kappa_u <= 0:
#         raise ValueError("Bounds must satisfy H(kappa_l) <= 0 < H(kappa_u).")

#     slope = float('nan')

#     # If the lower bracket is already in the frontier, return the solution
#     if abs(H_kappa_l) <= 1e-12:
#         rep = problem.report(snap_l, eta_l, cvar_l, obj_l)
#         rep.update({"VaR": eta_l, "CVaR": cvar_l, "slope": slope, "iters": 0, "call_secant": False,
#                     # "memory": m, 
#                     "nvars": sum(1 for _ in m.component_data_objects(pyo.Var, active=True)),
#                     "ncons": sum(1 for _ in m.component_data_objects(pyo.Constraint, active=True))})
#         return rep

#     hist: List[float] = [kappa_l]
#     theta = theta_0
#     for k in range(1, max_iter+1):
#         if kappa_u - kappa_l <= eps:
#             rep = problem.report(snap_l, eta_l, cvar_l, obj_l)
#             rep.update({"VaR": eta_l, "CVaR": cvar_l, "slope": slope, "iters": k, "call_secant": False,
#                     # "memory": m, 
#                     "nvars": sum(1 for _ in m.component_data_objects(pyo.Var, active=True)),
#                     "ncons": sum(1 for _ in m.component_data_objects(pyo.Constraint, active=True))})
#             return rep

#         if theta < theta_min:
#             break

#         kappa_c = kappa_l - theta * H_kappa_l
#         hist.append(kappa_c)

#         if kappa_c <= kappa_l or kappa_c >= kappa_u:
#             kappa_c = 0.5 * (kappa_l + kappa_u)

#         snap_c, _, obj_c, g_c, m = problem.SolveMaster(Omega_all, kappa_c, pf0, snap_l)
#         H_kappa_c = np.quantile(g_c, pf0, method="higher")
#         slope = theta

#         if H_kappa_c > 0:
#             kappa_u = kappa_c
#             H_kappa_u = H_kappa_c
#             theta = theta * 0.5
#         else:
#             # TODO: Maybe this is not necessary
#             # ESTO ES CONSISTENTE EN CUANTO AL NUMERO DE ITERACIONES QUE HACE PERO SE PUEDE MEJORAR EL TIEMPO SIN INCLUIRLO
#             # theta = theta_0 
#             # theta = min(theta_0, 1.5 * theta)

#             snap_l, obj_l, g_l = snap_c, obj_c, g_c
#             eta_l, cvar_l = varlp.solve(np.asarray(g_c))
#             kappa_l = kappa_c
#             H_kappa_l = H_kappa_c

#     return SecantCVaRCC(problem, pf0, eps, kappa_l, kappa_u, H_kappa_l, H_kappa_u, tau, max_iter, snap_l, eta_l, cvar_l, obj_l)

def UnitSlopeCVaRCC(
        problem: BaseProblem,
        pf0: float,
        eps: float = 1e-6,
        kappa_l: float = 0.0,
        kappa_u: float = None,
        tau: float = 0.1,
        theta_0: float = 1.0,
        theta_min: float = 1e-2,
        max_iter: int = 100,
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

    warm = None
    Omega_all = _all_indices(problem)
    n_all = len(list(Omega_all))
    varlp = VarCvarLPCache(n_all, pf0)

    # Incumbent solution initialization
    snap_l, _, obj_l, g_l, m = problem.SolveMaster(Omega_all, kappa_l, pf0, warm)
    eta_l, cvar_l = varlp.solve(np.asarray(g_l))
    H_kappa_l = np.quantile(g_l, pf0, method="higher")
    
    # Automatic selection of kappa_u if not provided
    if kappa_u is None:
        kappa_u = - eta_l
        snap_u, _, obj_u, g_u, _ = problem.SolveMaster(Omega_all, kappa_u, pf0, warm)
        eta_u, cvar_u = varlp.solve(np.asarray(g_u))
        H_kappa_u = np.quantile(g_u, pf0, method="higher")
        while H_kappa_u <= 0:
            kappa_u = kappa_u * 2
            snap_u, _, obj_u, g_u, _ = problem.SolveMaster(Omega_all, kappa_u, pf0, snap_u)
            eta_u, cvar_u = varlp.solve(np.asarray(g_u))
            H_kappa_u = np.quantile(g_u, pf0, method="higher")
    else:
        snap_u, _, obj_u, g_u, _ = problem.SolveMaster(Omega_all, kappa_u, pf0, warm)
        eta_u, cvar_u = varlp.solve(np.asarray(g_u))
        H_kappa_u = np.quantile(g_u, pf0, method="higher")

    if H_kappa_l > 0 or H_kappa_u <= 0:
        raise ValueError("Bounds must satisfy H(kappa_l) <= 0 < H(kappa_u).")

    slope = float('nan')

    hist: List[float] = [(kappa_l, kappa_u)]
    hist_slope: List[float] = []

    # If the lower bracket is already in the frontier, return the solution
    if abs(H_kappa_l) <= 1e-12:
        rep = problem.report(snap_l, eta_l, cvar_l, obj_l)
        rep.update({"VaR": eta_l, "CVaR": cvar_l, "slope": slope, "iters": 0, "call_secant": False,
                    "nvars": sum(1 for _ in m.component_data_objects(pyo.Var, active=True)),
                    "ncons": sum(1 for _ in m.component_data_objects(pyo.Constraint, active=True))})
        return rep, hist_slope, hist

    
    theta = theta_0
    kappa_c = kappa_l
    H_kappa_c = H_kappa_l
    w_n: list[float] = [kappa_u - kappa_l]
    for k in range(1, max_iter+1):
        hist.append((kappa_l, kappa_u))

        if w_n[-1] <= eps:
            rep = problem.report(snap_l, eta_l, cvar_l, obj_l)
            rep.update({"VaR": eta_l, "CVaR": cvar_l, "slope": slope, "iters": k, "call_secant": False,
                    "nvars": sum(1 for _ in m.component_data_objects(pyo.Var, active=True)),
                    "ncons": sum(1 for _ in m.component_data_objects(pyo.Constraint, active=True))})
            return rep, hist_slope, hist

        if theta < theta_min:
            break

        kappa_c = kappa_c - theta * H_kappa_c
        
        if kappa_c <= kappa_l or kappa_c >= kappa_u:
            kappa_c = 0.5 * (kappa_l + kappa_u)

        snap_c, _, obj_c, g_c, m = problem.SolveMaster(Omega_all, kappa_c, pf0, warm)
        H_kappa_c = np.quantile(g_c, pf0, method="higher")
        slope = theta
        hist_slope.append(slope)

        if H_kappa_c > 0:
            kappa_u = kappa_c
            H_kappa_u = H_kappa_c
            warm = snap_c
        else:
            snap_l, obj_l, g_l = snap_c, obj_c, g_c
            eta_l, cvar_l = varlp.solve(np.asarray(g_c))
            kappa_l = kappa_c
            H_kappa_l = H_kappa_c

        w_n.append(kappa_u - kappa_l)
        if w_n[-2] <= w_n[-1]:
            theta = 0.5 * theta

    for k2 in range(1, max_iter+1):
        denom = kappa_u - kappa_l
        slope = (H_kappa_u - H_kappa_l) / denom if abs(denom) > 1e-12 else float('nan')
        
        if denom <= eps:
            break
        
        kappa_c = kappa_u - H_kappa_u / slope if abs(slope) > 1e-12 else 0.5 * (kappa_l + kappa_u)

        if (
            kappa_c < kappa_l + tau * denom or
            kappa_c > kappa_u - tau * denom
        ):
            kappa_c = 0.5 * (kappa_l + kappa_u)

        snap_c, _, obj_c, g_c, m = problem.SolveMaster(Omega_all, kappa_c, pf0, warm)
        H_kappa_c = np.quantile(g_c, pf0, method="higher")
        hist.append(kappa_c)
        hist_slope.append(slope)

        if H_kappa_c > 0:
            kappa_u = kappa_c
            H_kappa_u = H_kappa_c
            warm = snap_c
        else:
            snap_l, obj_l, g_l = snap_c, obj_c, g_c
            eta_l, cvar_l = varlp.solve(np.asarray(g_c))
            kappa_l = kappa_c
            H_kappa_l = H_kappa_c
            warm = snap_c

    rep = problem.report(snap_l, eta_l, cvar_l, obj_l)
    rep.update({"VaR": eta_l, "CVaR": cvar_l, "slope": slope, "iters": (k,k2), "call_secant": True,
                # "memory": m, 
                "nvars": sum(1 for _ in m.component_data_objects(pyo.Var, active=True)),
                "ncons": sum(1 for _ in m.component_data_objects(pyo.Constraint, active=True))})
    return rep, hist_slope, hist

# ==========================
# Methodology 2: Secant
# ==========================


def SecantCVaRCC(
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

    if not (0.0 < tau < 0.5):
        raise ValueError("tau must satisfy 0 < tau < 0.5.")
    
    # warm = None 
    Omega_all = _all_indices(problem)
    n_all = len(list(Omega_all))
    varlp = VarCvarLPCache(n_all, pf0)

    if warm is not None:
        snap_l = warm

    if H_kappa_l is None:
        snap_l, _, obj_l, g_l, m = problem.SolveMaster(Omega_all, kappa_l, pf0, warm)
        eta_l, cvar_l = varlp.solve(np.asarray(g_l))
        H_kappa_l = np.quantile(g_l, pf0, method="higher")

    # Automatic selection of kappa_u if not provided
    if kappa_u is None:
        kappa_u = - eta_l
        snap_u, _, obj_u, g_u, _ = problem.SolveMaster(Omega_all, kappa_u, pf0, warm)
        eta_u, cvar_u = varlp.solve(np.asarray(g_u))
        H_kappa_u = np.quantile(g_u, pf0, method="higher")
        while H_kappa_u <= 0:
            kappa_u = kappa_u * 2
            snap_u, _, obj_u, g_u, _ = problem.SolveMaster(Omega_all, kappa_u, pf0, snap_u)
            eta_u, cvar_u = varlp.solve(np.asarray(g_u))
            H_kappa_u = np.quantile(g_u, pf0, method="higher")
    else:
        if H_kappa_u is None:
            snap_u, _, obj_u, g_u, _ = problem.SolveMaster(Omega_all, kappa_u, pf0, warm)
            eta_u, cvar_u = varlp.solve(np.asarray(g_u))
            H_kappa_u = np.quantile(g_u, pf0, method="higher")

    if H_kappa_l > 0 or H_kappa_u <= 0:
        raise ValueError("Bounds must satisfy H(kappa_l) <= 0 < H(kappa_u).")
    
    slope = float('nan')

    for k in range(1, max_iter+1):
        denom = kappa_u - kappa_l
        slope = (H_kappa_u - H_kappa_l) / denom if abs(denom) > 1e-12 else float('nan')

        if denom <= eps:
            break
        
        kappa_c = kappa_u - H_kappa_u / slope if abs(slope) > 1e-12 else 0.5 * (kappa_l + kappa_u)

        if (
            kappa_c < kappa_l + tau * denom or
            kappa_c > kappa_u - tau * denom
        ):
            kappa_c = 0.5 * (kappa_l + kappa_u)

        snap_c, _, obj_c, g_c, m = problem.SolveMaster(Omega_all, kappa_c, pf0, snap_l)
        eta_c, cvar_c = varlp.solve(np.asarray(g_c))
        H_kappa_c = np.quantile(g_c, pf0, method="higher")

        if H_kappa_c > 0:
            kappa_u = kappa_c
            H_kappa_u = H_kappa_c
        else:
            snap_l, obj_l, g_l = snap_c, obj_c, g_c
            eta_l, cvar_l = eta_c, cvar_c
            kappa_l = kappa_c
            H_kappa_l = H_kappa_c
    
    rep = problem.report(snap_l, eta_l, cvar_l, obj_l)
    rep.update({"VaR": eta_l, "CVaR": cvar_l, "slope": slope, "iters": k, "call_secant": True,
                # "memory": m, 
                "nvars": sum(1 for _ in m.component_data_objects(pyo.Var, active=True)),
                "ncons": sum(1 for _ in m.component_data_objects(pyo.Constraint, active=True))})
    return rep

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
        snapshot, eta_k, obj_k, gvals, m = problem.SolveMaster(Omega, kappa, alpha, warm)
        eta_check, cvar_check = VarCvarLPCache(len(gvals), alpha).solve(gvals)
        H_check = np.quantile(gvals, alpha, method="higher")
        new_idx = set(np.where(gvals >= H_check - delta)[0])
        prev_len = len(Omega)
        Omega.update(new_idx)
        warm = snapshot
        # TODO: Choose one of the following stopping criteria:
        if len(Omega) == prev_len or it >= max_inner:
        # if (cvar_check <= kappa and len(Omega) == prev_len) or it >= max_inner:
        # if cvar_check <= kappa or len(Omega) == prev_len or it >= max_inner:
        # if cvar_check <= kappa or it >= max_inner:
            return snapshot, eta_check, obj_k, Omega, it, gvals, cvar_check, m
        

# ==============================
# Methodology 3: Unit-Slope-AS
# ==============================

def OuterRootFinding_UnitSlope(
        problem: BaseProblem,
        pf0: float,
        eps: float = 1e-6,
        kappa_l: float = 0.0,
        kappa_u: float = None,
        tau: float = 0.1,
        theta_0: float = 1.0,
        theta_min: float = 1e-7,
        max_iter: int = 100,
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
    max_inner = 50

    warm = problem.deterministic_avg()
    g0 = problem.eval_g(warm)
    eta0, _ = VarCvarLPCache(len(g0), pf0).solve(g0)
    Omega = set(np.where(g0 >= eta0 - eps)[0])
    
    # Evaluate lower bound
    snap_l, eta_l, obj_l, Omega, _, g_l, cvar_l, m = ActiveSetInnerLoop(
        problem, pf0, kappa_l, Omega, warm, max_inner
    )
    H_kappa_l = np.quantile(g_l, pf0, method="higher")

    # Automatic selection of kappa_u if not provided
    if kappa_u is None:
        kappa_u = - eta_l
        snap_u, eta_u, obj_u, Omega, _, g_u, cvar_u, _ = ActiveSetInnerLoop(
            problem, pf0, kappa_u, Omega, snap_l, max_inner
        )
        H_kappa_u = np.quantile(g_u, pf0, method="higher")
        while H_kappa_u <= 0:
            kappa_u = kappa_u * 2
            snap_u, eta_u, obj_u, Omega, _, g_u, cvar_u, _ = ActiveSetInnerLoop(
                problem, pf0, kappa_u, Omega, snap_l, max_inner
            )
            H_kappa_u = np.quantile(g_u, pf0, method="higher")
    else:
        snap_u, eta_u, obj_u, Omega, _, g_u, cvar_u, _ = ActiveSetInnerLoop(
            problem, pf0, kappa_u, Omega, snap_l, max_inner
        )
        H_kappa_u = np.quantile(g_u, pf0, method="higher")

    if H_kappa_l > 0 or H_kappa_u <= 0:
        raise ValueError("Bounds must satisfy H(kappa_l) <= 0 < H(kappa_u).")

    slope = float("nan")
    # If the lower bracket is already in the frontier, return the solution
    if H_kappa_l == 0:
        rep = problem.report(snap_l, eta_l, cvar_l, obj_l)
        rep.update({"VaR": eta_l, "CVaR": cvar_l, "slope": slope, "iters": 0, "call_secant": False,
                    # "memory": m, 
                    "nvars": sum(1 for _ in m.component_data_objects(pyo.Var, active=True)),
                    "ncons": sum(1 for _ in m.component_data_objects(pyo.Constraint, active=True))})
        return rep

    hist: List[float] = [kappa_l]
    theta = theta_0
    kappa_c = kappa_l
    H_kappa_c = H_kappa_l
    w_n: list[float] = [kappa_u - kappa_l]
    for k in range(1, max_iter + 1):
        hist.append((kappa_l, kappa_u))

        if w_n[-1] <= eps:
            rep = problem.report(snap_l, eta_l, cvar_l, obj_l)
            rep.update({"VaR": eta_l, "CVaR": cvar_l, "slope": slope, "iters": k, "call_secant": False,
                        # "memory": m, 
                        "nvars": sum(1 for _ in m.component_data_objects(pyo.Var, active=True)),
                        "ncons": sum(1 for _ in m.component_data_objects(pyo.Constraint, active=True))})
            return rep

        if theta < theta_min:
            break
    
        kappa_c = kappa_c - theta * H_kappa_c

        if kappa_c <= kappa_l or kappa_c >= kappa_u:
            kappa_c = 0.5 * (kappa_l + kappa_u)
        
        snap_c, eta_c, obj_c, Omega, _, g_c, cvar_c, m = ActiveSetInnerLoop(
            problem, pf0, kappa_c, Omega, warm, max_inner
        )
        H_kappa_c = np.quantile(g_c, pf0, method="higher")
        slope = theta

        if H_kappa_c > 0:
            kappa_u = kappa_c
            H_kappa_u = H_kappa_c
            warm = snap_c
        else:
            snap_l, obj_l, g_l = snap_c, obj_c, g_c
            eta_l, cvar_l = eta_c, cvar_c
            kappa_l = kappa_c
            H_kappa_l = H_kappa_c
            warm = snap_c
        
        w_n.append(kappa_u - kappa_l)
        if w_n[-2] <= w_n[-1]:
            theta = 0.5 * theta
    
    return OuterRootFinding_Secant(problem, pf0, eps, kappa_l, kappa_u, tau, max_iter)


# ==============================
# Methodology 4: Secant-AS
# ==============================

def OuterRootFinding_Secant(
    problem: BaseProblem, 
    pf0: float,
    eps: float = 1e-6,
    kappa_l: float = 0.0,
    kappa_u: float = None,
    tau: float = 0.1,
    max_iter: int = 100,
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
    if not (0.0 < tau < 0.5):
        raise ValueError("tau must satisfy 0 < tau < 0.5.")
    
    max_inner = 50
    eps_div = 1e-12

    warm = problem.deterministic_avg()
    g0 = problem.eval_g(warm)
    eta0, _ = VarCvarLPCache(len(g0), pf0).solve(g0)
    Omega = set(np.where(g0 >= eta0 - eps)[0])


    # Evaluate lower bound
    snap_l, eta_l, obj_l, Omega, _, g_l, cvar_l, m = ActiveSetInnerLoop(
        problem, pf0, kappa_l, Omega, warm, max_inner
    )
    H_kappa_l = np.quantile(g_l, pf0, method="higher")
    # Automatic selection of kappa_u if not provided
    if kappa_u is None:
        kappa_u = - eta_l
        snap_u, eta_u, obj_u, Omega, _, g_u, cvar_u, _ = ActiveSetInnerLoop(
            problem, pf0, kappa_u, Omega, snap_l, max_inner
        )
        H_kappa_u = np.quantile(g_u, pf0, method="higher")
        while H_kappa_u <= 0:
            kappa_u = kappa_u * 2
            snap_u, eta_u, obj_u, Omega, _, g_u, cvar_u, _ = ActiveSetInnerLoop(
                problem, pf0, kappa_u, Omega, snap_l, max_inner
            )
            H_kappa_u = np.quantile(g_u, pf0, method="higher")
    else:
        snap_u, eta_u, obj_u, Omega, _, g_u, cvar_u, _ = ActiveSetInnerLoop(
            problem, pf0, kappa_u, Omega, snap_l, max_inner
        )
        H_kappa_u = np.quantile(g_u, pf0, method="higher")

    if H_kappa_l > 0 or H_kappa_u <= 0:
        raise ValueError("Bounds must satisfy H(kappa_l) <= 0 < H(kappa_u).")
    
    slope = float("nan")

    for k in range(1, max_iter+1):
        denom = kappa_u - kappa_l
        slope = (H_kappa_u - H_kappa_l) / denom if abs(denom) > eps_div else float("nan")

        if denom <= eps:
            break
    
        kappa_c = kappa_u - H_kappa_u / slope if abs(slope) > 1e-12 else 0.5 * (kappa_l + kappa_u)

        if (
            kappa_c < kappa_l + tau * denom or
            kappa_c > kappa_u - tau * denom
        ):
            kappa_c = 0.5 * (kappa_l + kappa_u)

        snap_c, eta_c, obj_c, Omega, _, g_c, cvar_c, m = ActiveSetInnerLoop(
            problem, pf0, kappa_c, Omega, warm, max_inner
        )
        H_kappa_c = np.quantile(g_c, pf0, method="higher")
        if H_kappa_c > 0:
            kappa_u = kappa_c
            H_kappa_u = H_kappa_c
        else:
            snap_l, obj_l, g_l = snap_c, obj_c, g_c
            eta_l, cvar_l = eta_c, cvar_c
            kappa_l = kappa_c
            H_kappa_l = H_kappa_c
    
    rep = problem.report(snap_l, eta_l, cvar_l, obj_l)
    rep.update({"VaR": eta_l, "CVaR": cvar_l, "slope": slope, "iters": k, "call_secant": True,
                # "memory": m, 
                "nvars": sum(1 for _ in m.component_data_objects(pyo.Var, active=True)),
                "ncons": sum(1 for _ in m.component_data_objects(pyo.Constraint, active=True))})
    return rep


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
        # "memory": res.get("memory", ""),
        "nvars": res.get("nvars", ""),
        "ncons": res.get("ncons", ""),
    }
    return out



