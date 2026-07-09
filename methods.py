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


def BisectionCVaRCC(
    problem: BaseProblem,
    pf0: float,
    eps_h: float = 1e-6,
    eps_k: float = 1e-6,
    kappa_l: float = 0.0,
    kappa_u: float = None,
    max_iter: int = 50,
    warm: Any = None,
    logger: bool = True,
) -> Dict[str, Any]:
    if logger:
        log = get_logger("BisectionCVaRCC", level="INFO")
        log.info(f"Starting BisectionCVaRCC for problem {problem.name} with pf0={pf0}, eps_h={eps_h}, eps_k={eps_k}, max_iter={max_iter}")

    # Fix scenarios used (ALL)
    Omega_all = _all_indices(problem)
    n_all = len(list(Omega_all))
    varlp = VarCvarLPCache(n_all, pf0)

    # Solve for lower bound
    x_kappa_l, _, obj_l, g_l, nvars_l, ncons_l = problem.SolveMaster(Omega_all, kappa_l, pf0, warm=warm)
    eta_l, cvar_l = varlp.solve(np.asarray(g_l))
    H_l = np.quantile(g_l, pf0, method="inverted_cdf")
    
    # Solve for upper bound
    x_kappa_u, _, obj_u, g_u, nvars_u, ncons_u = problem.SolveMaster(Omega_all, kappa_u, pf0, warm=x_kappa_l)
    eta_u, cvar_u = varlp.solve(np.asarray(g_u))
    H_u = np.quantile(g_u, pf0, method="inverted_cdf")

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
        x_kappa_c, _, obj_c, g_c, nvars_c, ncons_c = problem.SolveMaster(Omega_all, kappa_c, pf0, warm=x_kappa_c)
        eta_c, cvar_c = varlp.solve(np.asarray(g_c))
        H_c = np.quantile(g_c, pf0, method="inverted_cdf")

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

def DampedUnitSlopeCVaRCC(
    problem: BaseProblem,
    pf0: float,
    eps_h: float = 1e-6,
    eps_k: float = 1e-6,
    kappa_l: float = 0.0,
    kappa_u: float = None,
    theta_min: float = 1e-3,
    max_iter: int = 50,
    warm: Any = None,
    logger: bool = True,
) -> Dict[str, Any]:
    if logger:
        log = get_logger("DampedUnitSlopeCVaRCC", level="INFO")
        log.info(f"Starting DampedUnitSlopeCVaRCC for problem {problem.name} with pf0={pf0}, eps_h={eps_h}, eps_k={eps_k}, max_iter={max_iter}")

    # Fix scenarios used (ALL)
    Omega_all = _all_indices(problem)
    n_all = len(list(Omega_all))
    varlp = VarCvarLPCache(n_all, pf0)

    # Solve for lower bound
    x_kappa_l, _, obj_l, g_l, nvars_l, ncons_l = problem.SolveMaster(Omega_all, kappa_l, pf0, warm=warm)
    eta_l, cvar_l = varlp.solve(np.asarray(g_l))
    H_l = np.quantile(g_l, pf0, method="inverted_cdf")
    
    # Solve for upper bound
    x_kappa_u, _, obj_u, g_u, nvars_u, ncons_u = problem.SolveMaster(Omega_all, kappa_u, pf0, warm=x_kappa_l)
    eta_u, cvar_u = varlp.solve(np.asarray(g_u))
    H_u = np.quantile(g_u, pf0, method="inverted_cdf")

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
                problem, pf0, eps_h, eps_k, kappa_l, kappa_u, max_iter - n, warm=x_safe, logger=logger
            )
        
        # First value that is inside the bracket
        idx = inside.argmax()
        slope = theta_arrays[idx]
        kappa_trial = kappa_trial_list[idx]  

        x_kappa_trial, _, obj_trial, g_trial, nvars_trial, ncons_trial = problem.SolveMaster(Omega_all, kappa_trial, pf0, warm=x_kappa_c)
        eta_trial, cvar_trial = varlp.solve(np.asarray(g_trial))
        H_trial = np.quantile(g_trial, pf0, method="inverted_cdf")
        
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
                problem, pf0, eps_h, eps_k, kappa_l, kappa_u, max_iter - n, warm=x_safe, logger=logger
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
                problem, pf0, eps_h, eps_k, kappa_l, kappa_u, max_iter - n, warm=x_safe, logger=logger
            )


def ActiveSetCG(
    problem: BaseProblem,
    pf0: float,
    kappa: float,
    Omega: Iterable[int],
    warm: Any = None,
    max_iter: int = 100,
    log: Any = None,
) -> Tuple[Dict[str, Any], float, float, Iterable, int, np.ndarray, float, int, int]:
    """
    Parameters
    ----------
    problem : BaseProblem
        _description_
    pf0 : float
        _description_
    kappa : float
        _description_
    Omega : Iterable[int]
        _description_
    warm : Any, optional
        _description_, by default None
    max_iter : int, optional
        _description_, by default 100
    log : Any, optional
        _description_, by default None

    Returns
    -------
    Tuple[Dict[str, Any], float, float, Iterable, int, np.ndarray, float, int, int]
        _description_
    """

    if getattr(problem, "ne", None) is not None:
        ne_problem = problem.ne
    if getattr(problem, "S",  None) is not None:
        ne_problem = problem.S
    Omega = set(Omega)
    warm = dict(warm) if warm is not None else None

    # Apply active set method
    r = 0
    while r < max_iter:
        r += 1
        if log is not None: 
            log.info(f"Active set method iter {r}: Active scen {len(list(Omega))} of {ne_problem} scenarios.")
        # g_r is the losses over the full scenario set
        warm, _, obj_r, g_r, nvars_r, ncons_r = problem.SolveMaster(Omega, kappa, pf0, warm=warm)

        eta_r, cvar_r = VarCvarLPCache(ne_problem, pf0).solve(g_r)
        H_r = np.quantile(g_r, pf0, method="inverted_cdf")

        if cvar_r <= kappa:
            return warm, H_r, obj_r, Omega, r, g_r, cvar_r, nvars_r, ncons_r
        else:
            # Sort losses in decreasing order
            sorted_scen = -np.sort(-g_r)
            # Argmax return the first index where True
            idx_m = np.argmax(np.cumsum(np.ones(ne_problem)) / ne_problem >= 1-pf0)
            tail_scen = set(np.where(g_r >= sorted_scen[idx_m])[0])
            Omega.update(tail_scen)
        

def CVaRCC(
    problem: BaseProblem,
    pf0: float,
    eps_h: float = 1e-6,
    eps_k: float = 1e-6,
    kappa_l: float = 0.0,
    kappa_u: float = None,
    unit_slope: bool = True,
    AS: bool = True,
    theta_min: float = 1e-3,
    max_iter: int = 50,
    warm: Any = None,
    logger: bool = True,
) -> Dict[str, Any]:
    
    if logger:
        log = get_logger("CVaRCC", level="INFO")
        log.info(f"Starting CVaRCC for problem {problem.name}")
        log.info("-"*50)
        log.info(f"Config: Unit-Slope: {unit_slope}, Active-Set: {AS}")
        log.info(f"pf0={pf0}, eps_h={eps_h}, eps_k={eps_k}, max_iter={max_iter}")
        log.info("-"*50)

    # Fix scenarios used (ALL)
    if AS:
        warm = problem.deterministic_avg()
        g0 = problem.eval_g(warm)
        sorted_scen = -np.sort(-g0)
        idx_m = np.argmax(np.cumsum(np.ones_like(g0)) / len(g0) >= 1-pf0)
        Omega = set(np.where(-g0 >= sorted_scen[idx_m])[0])
    else:
        Omega = _all_indices(problem)

    # Solve for lower bound
    x_kappa_l, H_l, obj_l, Omega_l, r_l, g_l, cvar_l, nvars_l, ncons_l = ActiveSetCG(
        problem = problem,
        pf0 = pf0,
        kappa = kappa_l,
        Omega = Omega,
        warm = warm,
        max_iter = 100,
        log = log if logger else None,
    )
    # Solve for upper bound
    x_kappa_u, H_u, obj_u, Omega_u, r_u, g_u, cvar_u, nvars_u, ncons_u = ActiveSetCG(
        problem = problem,
        pf0 = pf0,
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
    cvar_safe, g_safe = cvar_l, g_l

    if abs(H_l) <= eps_h:
        cc_prob = np.mean(g_l <= 0)
        rep = problem.report(x_kappa_l, H_l, cvar_l, obj_l)
        rep.update({
            "VaR": H_l, "CVaR": cvar_l, "slope": float('nan'),
            "iters": 0, "call_secant": False, "nvars": nvars_l,
            "ncons": ncons_l, "CC_prob": cc_prob, "H": H_l,
            "kappa": kappa_l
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
                # First value that is inside the bracket
                idx = inside.argmax()
                slope = theta_arrays[idx]
                kappa_trial = kappa_trial_list[idx]
        else:
            kappa_trial = 0.5 * (kappa_l + kappa_u)
            slope = float('nan')  # Not used in this case

        Omega_trial = Omega_l.union(Omega_u) if AS else Omega
        x_kappa_trial, H_trial, obj_trial, Omega_trial, r_trial, g_trial, cvar_trial, nvars_trial, ncons_trial = ActiveSetCG(
            problem = problem,
            pf0 = pf0,
            kappa = kappa_trial,
            Omega = Omega_trial,
            warm = x_kappa_c,
            max_iter = 100,
            log = log if logger else None,
        )
        
        if logger:
            log.info("-"*50)
            log.info(f"Iter {n}: w_n: {kappa_u - kappa_l:.6f}, theta: {slope:.6f}")
            log.info(f"         kappa_l={kappa_l:.7f}, H(kappa_l)={H_l:.7f}, cvar_l={cvar_l:.4f}")
            log.info(f"         kappa_u={kappa_u:.7f}, H(kappa_u)={H_u:.7f}, cvar_u={cvar_u:.4f}")
            log.info(f"         kappa_t={kappa_trial:.7f}, H(kappa_t)={H_trial:.7f}, cvar_t={cvar_trial:.4f}")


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
                    "VaR": H_safe, "CVaR": cvar_safe, "slope": slope,
                    "iters": n, "call_secant": False, "nvars": nvars_safe,
                    "ncons": ncons_safe, "CC_prob": cc_prob, "H": H_safe,
                    "kappa": kappa_safe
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
                pf0 = pf0,
                kappa = kappa_trial,
                Omega = Omega_trial,
                warm = warm,
                max_iter = 100,
                log = log if logger else None,
            )
            if logger:
                log.info(f"Iter {n}: w_n: {kappa_u - kappa_l:.6f}, w_old: {w_old:.6f}")
                log.info(f"         kappa_l={kappa_l:.7f}, H(kappa_l)={H_l:.7f}, cvar_l={cvar_l:.4f}")
                log.info(f"         kappa_u={kappa_u:.7f}, H(kappa_u)={H_u:.7f}, cvar_u={cvar_u:.4f}")
                log.info(f"         kappa_t={kappa_trial:.7f}, H(kappa_t)={H_trial:.7f}, cvar_t={cvar_trial:.4f}")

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
                        "VaR": H_safe, "CVaR": cvar_safe, "slope": slope,
                        "iters": n, "call_secant": False, "nvars": nvars_safe,
                        "ncons": ncons_safe, "CC_prob": cc_prob, "H": H_safe,
                        "kappa": kappa_safe
                    })
                    return rep
            else:
                kappa_u, H_u, Omega_u = kappa_trial, H_trial, Omega_trial
        
        x_kappa_c, kappa_c, H_C = x_kappa_trial, kappa_trial, H_trial
    
    cc_prob = np.mean(g_safe <= 0)
    rep = problem.report(x_safe, H_safe, cvar_safe, obj_safe)
    rep.update({
        "VaR": H_safe, "CVaR": cvar_safe, "slope": slope,
        "iters": n, "call_secant": False, "nvars": nvars_safe,
        "ncons": ncons_safe, "CC_prob": cc_prob, "H": H_safe,
        "kappa": kappa_safe
    })
    return rep


# ==========================
#   Algoritmos antiguos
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
    H_kappa_c = np.quantile(g_c, pf0, method="higher")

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
        H_kappa_c = np.quantile(g_c, pf0, method="higher")
        slope = theta
        hist_slope.append(slope)

        # Usefull for Regula-Falsi call
        if H_kappa_c > 0:
            kappa_u = kappa_c
            H_kappa_u = H_kappa_c
        else:
            snap_l = snap_c
            kappa_l = kappa_c
            H_kappa_l = H_kappa_c


        if logger:
            log.info(f"Iter {k}: kappa={kappa_c:.4f}, H(kappa_c)={H_kappa_c:.4f}, eta_c={eta_c:.4f}, cvar_c={cvar_c:.4f}, slope={slope:.4f}, theta={theta:.4f}")
            log.info(f"         snap={format_dict_values(snap_c)}")
        
        w_n.append(abs(kappas[-1] - kappa_best))
        # If we do not improve the solution, reduce damping factor
        if w_best <= w_n[-1]:
        # if abs(H_kappa_best) < abs(H_kappa_c):
            theta = 0.5 * theta
        # If we improve the sol, update the best kappa and best error
        else:
            kappa_best, H_kappa_best = kappa_c, H_kappa_c
            w_best = w_n[-1]
        
        if abs(H_kappa_c) <= eps and H_kappa_c <= 0:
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
        H_kappa_l = np.quantile(g_l, pf0, method="higher")

    # Automatic selection of kappa_u if not provided
    if kappa_u is None:
        kappa_u = - 2*H_kappa_l
        snap_u, _, obj_u, g_u, _, _ = problem.SolveMaster(Omega_all, kappa_u, pf0, warm)
        eta_u, cvar_u = varlp.solve(np.asarray(g_u))
        H_kappa_u = np.quantile(g_u, pf0, method="higher")
        while H_kappa_u <= 1e-6:
            kappa_u = kappa_u * 2
            snap_u, _, obj_u, g_u, _, _ = problem.SolveMaster(Omega_all, kappa_u, pf0, snap_u)
            eta_u, cvar_u = varlp.solve(np.asarray(g_u))
            H_kappa_u = np.quantile(g_u, pf0, method="higher")
    else:
        if H_kappa_u is None:
            snap_u, _, obj_u, g_u, _, _ = problem.SolveMaster(Omega_all, kappa_u, pf0, warm)
            eta_u, cvar_u = varlp.solve(np.asarray(g_u))
            H_kappa_u = np.quantile(g_u, pf0, method="higher")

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
        H_kappa_c = np.quantile(g_c, pf0, method="higher")
        hist.append((kappa_c, H_kappa_c))

        if H_kappa_c > 0:
            kappa_u = kappa_c
            H_kappa_u = H_kappa_c
        else:
            kappa_l = kappa_c
            H_kappa_l = H_kappa_c

        if logger:
            log.info(f"Iter {k}: kappa={kappa_c:.3f}, H(kappa_c)={H_kappa_c:.3f}, eta_c={eta_c:.3f}, cvar_c={cvar_c:.3f}, slope={slope:.3f}")
            log.info(f"Iter {k}: kappa_l={kappa_l}, H(kappa_l)={H_kappa_l}")
            log.info(f"Iter {k}: kappa_u={kappa_u}, H(kappa_u)={H_kappa_u}")
            # log.info(f"         snap={format_dict_values(snap_c)}")

        if abs(H_kappa_c) <= eps and H_kappa_c <= 0:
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
    H_kappa_c = np.quantile(g_c, pf0, method="higher")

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
        H_kappa_c = np.quantile(g_c, pf0, method="higher")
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

        if abs(H_kappa_c) <= eps and H_kappa_c <= 0:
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
    H_kappa_l = np.quantile(g_l, pf0, method="higher")
    # Automatic selection of kappa_u if not provided
    if kappa_u is None:
        kappa_u = - 2*H_kappa_l
        snap_u, eta_u, obj_u, Omega, _, g_u, cvar_u, _, _ = ActiveSetInnerLoop(
            problem, pf0, kappa_u, Omega, snap_l, max_inner
        )
        H_kappa_u = np.quantile(g_u, pf0, method="higher")
        while H_kappa_u <= 1e-6:
            kappa_u = kappa_u * 2
            snap_u, eta_u, obj_u, Omega, _, g_u, cvar_u, _, _ = ActiveSetInnerLoop(
                problem, pf0, kappa_u, Omega, snap_l, max_inner
            )
            H_kappa_u = np.quantile(g_u, pf0, method="higher")
    else:
        snap_u, eta_u, obj_u, Omega, _, g_u, cvar_u, _, _ = ActiveSetInnerLoop(
            problem, pf0, kappa_u, Omega, snap_l, max_inner
        )
        H_kappa_u = np.quantile(g_u, pf0, method="higher")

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
        H_kappa_c = np.quantile(g_c, pf0, method="higher")
        hist.append((kappa_c, H_kappa_c))

        if H_kappa_c > 0:
            kappa_u = kappa_c
            H_kappa_u = H_kappa_c
        else:
            kappa_l = kappa_c
            H_kappa_l = H_kappa_c
        
        if logger:
            log.info(f"Iter {k}: kappa={kappa_c:.3f}, H(kappa_c)={H_kappa_c:.3f}, eta_c={eta_c:.3f}, cvar_c={cvar_c:.3f}, slope={slope:.3f}")
            log.info(f"Iter {k}: kappa_l={kappa_l}, H(kappa_l)={H_kappa_l}")
            log.info(f"Iter {k}: kappa_u={kappa_u}, H(kappa_u)={H_kappa_u}")
            # log.info(f"         snap={format_dict_values(snap_c)}")
        
        if abs(H_kappa_c) <= eps and H_kappa_c <= 0:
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



