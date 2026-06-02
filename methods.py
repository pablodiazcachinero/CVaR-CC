from __future__ import annotations
from typing import Dict, Tuple, Any, List, Iterable
import numpy as np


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

    x_kappa, eta, _,_ = problem.SolveMaster(omega, kappa, pf0, warm=None)

    return np.quantile(problem.eval_g(x_kappa), pf0, method="higher"), eta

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

def UnitSlopeCVaRCC(
        problem: BaseProblem,
        pf0: float,
        eps: float = 1e-6,
        kappa_l: float = 0.0,
        kappa_u: float = None,
        tau: float = 0.1,
        theta_0: float = 1.0,
        theta_min: float = 1e-4,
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
    snap_l, _, obj_l, g_l = problem.SolveMaster(Omega_all, kappa_l, pf0, warm)
    eta_l, cvar_l = varlp.solve(np.asarray(g_l))
    H_kappa_l = np.quantile(g_l, pf0, method="higher")
    
    # Automatic selection of kappa_u if not provided
    if kappa_u is None:
        kappa_u = - eta_l / 4
        snap_u, _, obj_u, g_u = problem.SolveMaster(Omega_all, kappa_u, pf0, warm)
        eta_u, cvar_u = varlp.solve(np.asarray(g_u))
        H_kappa_u = np.quantile(g_u, pf0, method="higher")
        while H_kappa_u <= 0:
            kappa_u = kappa_u * 2
            snap_u, _, obj_u, g_u = problem.SolveMaster(Omega_all, kappa_u, pf0, warm)
            eta_u, cvar_u = varlp.solve(np.asarray(g_u))
            H_kappa_u = np.quantile(g_u, pf0, method="higher")
    else:
        snap_u, _, obj_u, g_u = problem.SolveMaster(Omega_all, kappa_u, pf0, warm)
        eta_u, cvar_u = varlp.solve(np.asarray(g_u))
        H_kappa_u = np.quantile(g_u, pf0, method="higher")

    if H_kappa_l > 0 or H_kappa_u <= 0:
        raise ValueError("Bounds must satisfy H(kappa_l) <= 0 < H(kappa_u).")

    slope = float('nan')

    # If the lower bracket is already in the frontier, return the solution
    if H_kappa_l == 0:
        rep = problem.report(snap_l, eta_l, cvar_l, obj_l)
        rep.update({"VaR": eta_l, "CVaR": cvar_l, "slope": slope, "iters": 0})
        return rep

    hist: List[float] = [kappa_l]
    theta = theta_0
    for k in range(1, max_iter+1):
        if kappa_u - kappa_l <= eps:
            rep = problem.report(snap_l, eta_l, cvar_l, obj_l)
            rep.update({"VaR": eta_l, "CVaR": cvar_l, "slope": slope, "iters": k})
            return rep

        if theta < theta_min:
            break

        kappa_c = kappa_l - theta * H_kappa_l
        hist.append(kappa_c)
        if kappa_c <= kappa_l or kappa_c >= kappa_u:
            kappa_c = 0.5 * (kappa_l + kappa_u)

        snap_c, _, obj_c, g_c = problem.SolveMaster(Omega_all, kappa_c, pf0, warm)
        eta_c, cvar_c = varlp.solve(np.asarray(g_c))
        H_kappa_c = np.quantile(g_c, pf0, method="higher")

        if H_kappa_c > 0:
            kappa_u = kappa_c
            H_kappa_u = H_kappa_c
            theta = theta * 0.5
        else:
            snap_l, obj_l, g_l = snap_c, obj_c, g_c
            eta_l, cvar_l = eta_c, cvar_c
            kappa_l = kappa_c
            H_kappa_l = H_kappa_c
            return SecantCVaRCC(problem, pf0, eps, kappa_l, kappa_u, tau, max_iter, snap_l)

    # rep = problem.report(snap_l, eta_l, cvar_l, obj_l)
    # rep.update({"VaR": eta_l, "CVaR": cvar_l, "slope": slope, "iters": k})
    # return rep
    return SecantCVaRCC(problem, pf0, eps, kappa_l, kappa_u, tau, max_iter, snap_l)




    # unit_iters = 0
    # w_n = kappa_u - kappa_l
    # while w_n > eps:
    #     # Try unit-slope accelerations
    #     success, kappa_l, kappa_u, H_kappa_l, H_kappa_u, x_new, obj_new, g_new = (
    #         UnitSlopeAcceleration(
    #             problem=problem,
    #             pf0=pf0,
    #             kappa_l=kappa_l,
    #             kappa_u=kappa_u,
    #             H_kappa_l=H_kappa_l,
    #             H_kappa_u=H_kappa_u,
    #             theta_0=theta_0,
    #             theta_min=theta_min,
    #             warm=warm,
    #         )
    #     )

    #     unit_iters += 1
    #     w_n = kappa_u - kappa_l

    #     if success:
    #         x_safe = x_new
    #         obj_safe = obj_new
    #         g_safe = g_new
    #         eta_safe, cvar_safe = varlp.solve(np.asarray(g_safe))

    #         # Stopping criteria for unit-slope
    #         if w_n <= eps: 
    #             rep = problem.report(x_safe, eta_safe, cvar_safe, obj_safe)
    #             rep.update({
    #                 "VaR": eta_safe,
    #                 "CVaR": cvar_safe,
    #                 "kappa": kappa_l,
    #                 "H": H_kappa_l,
    #                 "iters": unit_iters,
    #                 "method": "unit-slope",
    #             })
    #             return rep
    #         continue

    #     else:
    #         # Unit-slope did not change the bracket, apply secant
    #         break

    # rep = SecantCVaRCC(
    #     problem=problem,
    #     pf0=pf0,
    #     eps=eps,
    #     kappa_l=kappa_l,
    #     kappa_u=kappa_u,
    #     tau=tau,
    # )

    # rep.update({
    #     "iters": unit_iters,
    #     "method": "unit-slope + secant",
    # })

    # return rep

# def UnitSlopeAcceleration(
#         problem: BaseProblem,
#         pf0: float,
#         kappa_l: float,
#         kappa_u: float,
#         H_kappa_l: float,
#         H_kappa_u: float,
#         theta_0: float = 1.0,
#         theta_min: float = 1e-4,
#         warm=None,
#     ):
#     """
#     Apply unit-slope acceleration

#     Parameters
#     ----------
#     problem : BaseProblem
#         Problem instance to solve.
#     pf0 : float
#         CVaR confidence level (e.g., 0.95).
#     kappa_l : float
#         Current lower bound for kappa.
#     kappa_u : float
#         Current upper bound for kappa.
#     H_kappa_l : float
#         Value of H(kappa_l).
#     H_kappa_u : float
#         Value of H(kappa_u).
#     theta_0 : float, optional
#         Initial step size for unit-slope acceleration, by default 1.0.
#     theta_min : float, optional
#         Minimum step size for unit-slope acceleration, by default 1e-4.
    
#     Returns
#     -------
#     success : bool
#         True if a new safe point was found, False otherwise.
#     kappa_l : float
#         Updated lower bound for kappa.
#     kappa_u : float
#         Updated upper bound for kappa.
#     H_kappa_l : float
#         Updated value of H(kappa_l).
#     H_kappa_u : float
#         Updated value of H(kappa_u).
#     x_safe : np.ndarray or None
#         New incumbent safe solution if success=True, None otherwise.
#     obj_safe : float or None
#         Objective value of the new incumbent safe solution if success=True, None otherwise.
#     g_safe : np.ndarray or None
#         g values of the new incumbent safe solution if success=True, None otherwise.
#     """

#     Omega = _all_indices(problem)

#     # If we are already in the frontier, return current safe sol
#     if H_kappa_l == 0:
#         x_safe, _, obj_safe, g_safe = problem.SolveMaster(
#             Omega, kappa_l, pf0, warm
#         )
#         return True, kappa_l, kappa_u, H_kappa_l, H_kappa_u, x_safe, obj_safe, g_safe

#     theta = theta_0

#     while theta >= theta_min:

#         # Unit-slope proposal
#         kappa_trial = kappa_l - theta * H_kappa_l

#         # Must be inside the bracket
#         if kappa_trial <= kappa_l or kappa_trial >= kappa_u:
#             kappa_trial = 0.5 * (kappa_l + kappa_u)

#         # Solve Master
#         x_trial, _, obj_trial, g_trial = problem.SolveMaster(
#             Omega, kappa_trial, pf0, warm
#         )
#         # Evaluate calibration signal
#         H_trial = np.quantile(g_trial, pf0, method="higher")

#         if H_trial <= 0:
#             # New safe point
#             kappa_l = kappa_trial
#             H_kappa_l = H_trial

#             return (
#                 True,
#                 kappa_l,
#                 kappa_u,
#                 H_kappa_l,
#                 H_kappa_u,
#                 x_trial,
#                 obj_trial,
#                 g_trial,
#             )

#         else:
#             # Unsafe point, update upper bound
#             kappa_u = kappa_trial
#             H_kappa_u = H_trial
#             # Reduce damping
#             theta *= 0.5

#     # If there is no safe point
#     return (
#         False,
#         kappa_l,
#         kappa_u,
#         H_kappa_l,
#         H_kappa_u,
#         None,
#         None,
#         None,
#     )

# ==========================
# Methodology 2: Secant
# ==========================


def SecantCVaRCC(
        problem: BaseProblem,
        pf0: float,   
        eps: float = 1e-6,
        kappa_l: float = 0.0,
        kappa_u: float = None, 
        tau: float = 0.1,
        max_iter: int = 100,
        warm: Any = None,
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

    snap_l, _, obj_l, g_l = problem.SolveMaster(Omega_all, kappa_l, pf0, warm)
    eta_l, cvar_l = varlp.solve(np.asarray(g_l))
    H_kappa_l = np.quantile(g_l, pf0, method="higher")

    # Automatic selection of kappa_u if not provided
    if kappa_u is None:
        kappa_u = - eta_l / 4
        snap_u, _, obj_u, g_u = problem.SolveMaster(Omega_all, kappa_u, pf0, warm)
        eta_u, cvar_u = varlp.solve(np.asarray(g_u))
        H_kappa_u = np.quantile(g_u, pf0, method="higher")
        while H_kappa_u <= 0:
            kappa_u = kappa_u * 2
            snap_u, _, obj_u, g_u = problem.SolveMaster(Omega_all, kappa_u, pf0, warm)
            eta_u, cvar_u = varlp.solve(np.asarray(g_u))
            H_kappa_u = np.quantile(g_u, pf0, method="higher")
    else:
        snap_u, _, obj_u, g_u = problem.SolveMaster(Omega_all, kappa_u, pf0, warm)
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

        snap_c, _, obj_c, g_c = problem.SolveMaster(Omega_all, kappa_c, pf0, warm)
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
    rep.update({"VaR": eta_l, "CVaR": cvar_l, "slope": slope, "iters": k})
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
        eps: float, 
        max_inner: int
    ) -> Tuple[Dict[str, Any], float, float, set, int, np.ndarray, float]:
    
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

def OuterRootFinding_UnitSlope(
        problem: BaseProblem,
        pf0: float,
        eps: float = 1e-6,
        kappa_l: float = 0.0,
        kappa_u: float = None,
        tau: float = 0.1,
        theta_0: float = 1.0,
        theta_min: float = 1e-4,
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

    max_k = 50
    max_inner = 50

    warm = problem.deterministic_avg()
    g0 = problem.eval_g(warm)
    eta0, _ = VarCvarLPCache(len(g0), pf0).solve(g0)
    Omega = set(np.where(g0 >= eta0 - eps)[0])
    
    # Evaluate lower bound
    snap_l, eta_l, obj_l, Omega, _, g_l, cvar_l = ActiveSetInnerLoop(
        problem, pf0, kappa_l, Omega, warm, eps, max_inner
    )
    H_kappa_l = np.quantile(g_l, pf0, method="higher")

    # Automatic selection of kappa_u if not provided
    if kappa_u is None:
        kappa_u = - eta_l / 4
        snap_u, eta_u, obj_u, Omega, _, g_u, cvar_u = ActiveSetInnerLoop(
            problem, pf0, kappa_u, Omega, snap_l, eps, max_inner
        )
        H_kappa_u = np.quantile(g_u, pf0, method="higher")
        while H_kappa_u <= 0:
            kappa_u = kappa_u * 2
            snap_u, eta_u, obj_u, Omega, _, g_u, cvar_u = ActiveSetInnerLoop(
                problem, pf0, kappa_u, Omega, snap_l, eps, max_inner
            )
            H_kappa_u = np.quantile(g_u, pf0, method="higher")
    else:
        snap_u, eta_u, obj_u, Omega, _, g_u, cvar_u = ActiveSetInnerLoop(
            problem, pf0, kappa_u, Omega, snap_l, eps, max_inner
        )
        H_kappa_u = np.quantile(g_u, pf0, method="higher")

    if H_kappa_l > 0 or H_kappa_u <= 0:
        raise ValueError("Bounds must satisfy H(kappa_l) <= 0 < H(kappa_u).")

    slope = float("nan")
    # If the lower bracket is already in the frontier, return the solution
    if H_kappa_l == 0:
        rep = problem.report(snap_l, eta_l, cvar_l, obj_l)
        rep.update({"VaR": eta_l, "CVaR": cvar_l, "slope": slope, "iters": 0})
        return rep

    hist: List[float] = [kappa_l]
    theta = theta_0
    for k in range(1, max_iter + 1):
        if kappa_u - kappa_l <= eps:
            rep = problem.report(snap_l, eta_l, cvar_l, obj_l)
            rep.update({"VaR": eta_l, "CVaR": cvar_l, "slope": slope, "iters": k})
            return rep

        if theta < theta_min:
            break
    
        kappa_c = kappa_l - theta * H_kappa_l
        hist.append(kappa_c)
        if kappa_c <= kappa_l or kappa_c >= kappa_u:
            kappa_c = 0.5 * (kappa_l + kappa_u)
        
        snap_c, eta_c, obj_c, Omega, _, g_c, cvar_c = ActiveSetInnerLoop(
            problem, pf0, kappa_c, Omega, snap_l, eps, max_inner
        )
        H_kappa_c = np.quantile(g_c, pf0, method="higher")

        if H_kappa_c > 0:
            kappa_u = kappa_c
            H_kappa_u = H_kappa_c
            theta = theta * 0.5
        else:
            snap_l, obj_l, g_l = snap_c, obj_c, g_c
            eta_l, cvar_l = eta_c, cvar_c
            kappa_l = kappa_c
            H_kappa_l = H_kappa_c
            return OuterRootFinding_Secant(problem, pf0, eps, kappa_l, kappa_u, tau)
    
    # rep = problem.report(snap_l, eta_l, cvar_l, obj_l)
    # rep.update({"VaR": eta_l, "CVaR": cvar_l, "slope": slope, "iters": k})
    # return rep
    return OuterRootFinding_Secant(problem, pf0, eps, kappa_l, kappa_u, tau, max_iter)



    # # Lower endpoint is the safe solution
    # x_safe = snap_l
    # eta_safe = eta_l
    # cvar_safe = cvar_l
    # obj_safe = obj_l
    # g_safe = g_l
    # theta = theta_0

    # warm = x_safe
    # iters = 0
    
    # w_n = kappa_u - kappa_l
    # while w_n > eps and iters < max_k:
    #     (
    #         success,
    #         kappa_l,
    #         kappa_u,
    #         H_kappa_l,
    #         H_kappa_u,
    #         x_new,
    #         obj_new,
    #         g_new,
    #         eta_new,
    #         cvar_new,
    #         Omega,
    #         warm,
    #     ) = UnitSlopeAcceleration_AS(
    #         problem=problem,
    #         pf0=pf0,
    #         kappa_l=kappa_l,
    #         kappa_u=kappa_u,
    #         H_kappa_l=H_kappa_l,
    #         H_kappa_u=H_kappa_u,
    #         Omega=Omega,
    #         warm=warm,
    #         eps=eps,
    #         max_inner=max_inner,
    #         theta_0=theta_0,
    #         theta_min=theta_min,
    #     )

    #     iters += 1
    #     w_n = kappa_u - kappa_l

    #     if success:
    #         x_safe = x_new
    #         obj_safe = obj_new
    #         g_safe = g_new
    #         eta_safe = eta_new
    #         cvar_safe = cvar_new
    #         warm = x_safe

    #         continue

    #     else:
    #         # If unit-slope fails, fall back to active-set secant.
    #         break
    # # Optional fallback to your active-set secant method.
    # if (kappa_u - kappa_l) > eps and abs(H_kappa_l) > eps:
    #     rep = OuterRootFinding_Secant(
    #         problem=problem,
    #         pf0=pf0,
    #         eps=eps,
    #         kappa_l=kappa_l,
    #         kappa_u=kappa_u,
    #         tau=tau,
    #     )

    #     rep.update({
    #         "iters": iters,
    #         "method": "unit-slope active-set + secant active-set",
    #     })

    #     return rep

    # rep = problem.report(x_safe, eta_safe, cvar_safe, obj_safe)

    # rep.update({
    #     "VaR": eta_safe,
    #     "CVaR": cvar_safe,
    #     "H": H_kappa_l,
    #     "kappa": kappa_l,
    #     "kappa_u": kappa_u,
    #     "kappa_width": kappa_u - kappa_l,
    #     "iters": iters,
    #     "active_set_size": len(Omega),
    #     "method": "unit-slope active-set",
    # })

    # return rep

def UnitSlopeAcceleration_AS(
        problem: BaseProblem,
        pf0: float,
        kappa_l: float,
        kappa_u: float,
        H_kappa_l: float,
        H_kappa_u: float,
        Omega: Iterable[int],
        warm: Dict[str, Any],
        eps: float = 1e-6,
        max_inner: int = 50,
        theta_0: float = 1.0,
        theta_min: float = 1e-4,
    ):
    """
    Unit-slope acceleration using ActiveSetInnerLoop.

    Parameters
    ----------
    problem : BaseProblem
        Problem instance to solve.
    pf0 : float
        CVaR confidence level (e.g., 0.95).
    kappa_l : float
        Current lower bound for kappa.
    kappa_u : float
        Current upper bound for kappa.
    H_kappa_l : float
        Value of H(kappa_l).
    H_kappa_u : float
        Value of H(kappa_u).
    theta_0 : float, optional
        Initial step size for unit-slope acceleration, by default 1.0.
    theta_min : float, optional
        Minimum step size for unit-slope acceleration, by default 1e-4.
    Omega : Iterable[int]
        Active set of scenario indices
    warm : Dict[str, Any]
        Warm start solution
    eps : float, optional
        Tolerance for convergence, by default 1e-6.
    max_inner : int, optional
        Maximum iterations for the active-set inner loop, by default 50.


    Returns
    -------
    success : bool
    kappa_l, kappa_u : float
    H_kappa_l, H_kappa_u : float
    x_safe : Dict[str, Any] or None
    obj_safe : float or None
    g_safe : np.ndarray or None
    eta_safe : float or None
    cvar_safe : float or None
    Omega : set
    warm_out : Dict[str, Any]
    """
    Omega = set(Omega)

    if H_kappa_l == 0:
        snap_l, eta_l, obj_l, Omega, _, g_l, cvar_l = ActiveSetInnerLoop(
            problem, pf0, kappa_l, Omega, warm, eps, max_inner
        )

        return (
            True,
            kappa_l,
            kappa_u,
            H_kappa_l,
            H_kappa_u,
            snap_l,
            obj_l,
            np.asarray(g_l),
            eta_l,
            cvar_l,
            Omega,
            snap_l,
        )

    theta = theta_0
    warm_current = warm

    while theta >= theta_min:

        # Unit-slope proposal:
        # Since H_kappa_l <= 0, this increases kappa.
        kappa_trial = kappa_l - theta * H_kappa_l

        # Keep trial point inside the bracket.
        if kappa_trial <= kappa_l or kappa_trial >= kappa_u:
            kappa_trial = 0.5 * (kappa_l + kappa_u)

        # Solve fixed-kappa subproblem with active-set inner loop.
        snap_trial, eta_trial, obj_trial, Omega, _, g_trial, cvar_trial = ActiveSetInnerLoop(
            problem, pf0, kappa_trial, Omega, warm_current, eps, max_inner
        )

        g_trial = np.asarray(g_trial)

        # Calibration signal from the paper
        H_trial = np.quantile(g_trial, pf0, method="higher")

        if H_trial <= 0:
            # Safe point: accept as new lower endpoint.
            kappa_l = kappa_trial
            H_kappa_l = H_trial

            return (
                True,
                kappa_l,
                kappa_u,
                H_kappa_l,
                H_kappa_u,
                snap_trial,
                obj_trial,
                g_trial,
                eta_trial,
                cvar_trial,
                Omega,
                snap_trial,
            )

        else:
            # Unsafe point: update upper endpoint and damp theta.
            kappa_u = kappa_trial
            H_kappa_u = H_trial

            theta *= 0.5

            # Optional: use unsafe snapshot as warm start.
            # Safer option: keep warm_current unchanged or use snap_trial.
            warm_current = snap_trial

    return (
        False,
        kappa_l,
        kappa_u,
        H_kappa_l,
        H_kappa_u,
        None,
        None,
        None,
        None,
        None,
        Omega,
        warm_current,
    )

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
    snap_l, eta_l, obj_l, Omega, _, g_l, cvar_l = ActiveSetInnerLoop(
        problem, pf0, kappa_l, Omega, warm, eps, max_inner
    )
    H_kappa_l = np.quantile(g_l, pf0, method="higher")
    # Automatic selection of kappa_u if not provided
    if kappa_u is None:
        kappa_u = - eta_l / 4
        snap_u, eta_u, obj_u, Omega, _, g_u, cvar_u = ActiveSetInnerLoop(
            problem, pf0, kappa_u, Omega, snap_l, eps, max_inner
        )
        H_kappa_u = np.quantile(g_u, pf0, method="higher")
        while H_kappa_u <= 0:
            kappa_u = kappa_u * 2
            snap_u, eta_u, obj_u, Omega, _, g_u, cvar_u = ActiveSetInnerLoop(
                problem, pf0, kappa_u, Omega, snap_l, eps, max_inner
            )
            H_kappa_u = np.quantile(g_u, pf0, method="higher")
    else:
        snap_u, eta_u, obj_u, Omega, _, g_u, cvar_u = ActiveSetInnerLoop(
            problem, pf0, kappa_u, Omega, snap_l, eps, max_inner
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

        snap_c, eta_c, obj_c, Omega, _, g_c, cvar_c = ActiveSetInnerLoop(
            problem, pf0, kappa_c, Omega, warm, eps, max_inner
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
    rep.update({"VaR": eta_l, "CVaR": cvar_l, "slope": slope, "iters": k})
    return rep

    # # Lower endpoint is the safe solution
    # x_safe = snap_l
    # eta_safe = eta_l
    # cvar_safe = cvar_l
    # obj_safe = obj_l
    # g_safe = g_l

    # slope = float("nan")

    # w_n = kappa_u - kappa_l
    # iters = 0
    # while w_n > eps and iters < max_k:

    #     denom = H_kappa_u - H_kappa_l
    #     if abs(denom) > eps_div:
    #         slope = denom / w_n
    #         kappa_c = kappa_u - H_kappa_u / slope
    #     else:
    #         slope = float("nan")
    #         kappa_c = 0.5 * (kappa_l + kappa_u)
        
    #     if (
    #         kappa_c < kappa_l + tau * w_n
    #         or kappa_c > kappa_u - tau * w_n
    #     ):
    #         kappa_c = 0.5 * (kappa_l + kappa_u)

    #     snap_c, eta_c, obj_c, Omega, _, g_c, cvar_c = ActiveSetInnerLoop(
    #         problem, pf0, kappa_c, Omega, x_safe, eps, max_inner
    #     )
    #     H_kappa_c = np.quantile(g_c, pf0, method="higher")

    #     if H_kappa_c > 0:
    #         kappa_u = kappa_c
    #         H_kappa_u = H_kappa_c
    #         snap_u = snap_c
    #         obj_u = obj_c
    #         cvar_u = cvar_c
    #         g_u = g_c
    #     else:
    #         kappa_l = kappa_c
    #         H_kappa_l = H_kappa_c

    #         x_safe = snap_c
    #         eta_safe = eta_c
    #         cvar_safe = cvar_c
    #         obj_safe = obj_c
    #         g_safe = g_c

    # rep = problem.report(x_safe, eta_safe, cvar_safe, obj_safe)

    # rep.update({
    #     "VaR": eta_safe,
    #     "CVaR": cvar_safe,
    #     "slope": slope,
    #     "iters": iters,
    #     "kappa_l": kappa_l,
    #     "kappa_u": kappa_u,
    #     "kappa_width": kappa_u - kappa_l,
    #     "active_set_size": len(Omega),
    # })

    # return rep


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
        "iters": 1
    }
    return out



