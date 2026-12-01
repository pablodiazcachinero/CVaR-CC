from __future__ import annotations

from collections.abc import Iterable
from typing import Any
import sys

import numpy as np

from logger import get_logger
from problems import BaseProblem
from methods_dro import ActiveSetCG, _weighted_tail, _union_Omega, _size_Omega

# =============================================================================
# DRO with bootstrap samples: option B2 (see docs/DRO_B2_CVaRCC.pdf)
#
# Same structure as methods_dro.py:
#   1. ActiveSetCG_B2  -> same inputs/outputs as ActiveSetCG. Only the samples in
#                         `beta` enter the master problem, but CVaR and H are
#                         evaluated over ALL bootstrap samples. If some sample out
#                         of beta violates CVaR_b(x) <= kappa, the most violated is
#                         added to beta and the master is solved again.
#   2. CVaRCC_B2       -> CVaRCC of methods_dro.py calling ActiveSetCG_B2.
#   3. DRO_CVaRCC_B2   -> same steps as DRO_CVaRCC3.
#
# Scenario sets: with bootstrap samples, Omega is a dict {b: Omega_b} with one scenario
# set per sample in beta. Each sample starts with its own tail and only receives the
# tail of its own weights when its CVaR constraint is violated (ActiveSetCG with a list).
#
# For every kappa, ActiveSetCG_B2 returns the same (x, H) as the ActiveSetCG used by
# DRO_CVaRCC3 (all samples in the master), so CVaRCC follows the same kappa path and
# DRO_CVaRCC_B2 returns the same solution as DRO_CVaRCC3 with only a few samples
# in the master problem.
# =============================================================================


# ===========================================
# Auxiliar: VaR/CVaR of all bootstrap samples
# ===========================================


def _weighted_var_cvar_all(g: np.ndarray, W: np.ndarray, p: float) -> tuple[np.ndarray, np.ndarray]:
    """
    VaR and CVaR of the losses g under every row of W (one row per bootstrap sample).
    Same values as calling methods_dro._weighted_var_cvar row by row, but g is
    sorted only once.
    """
    g = np.asarray(g, dtype=float)
    W = np.atleast_2d(np.asarray(W, dtype=float))
    order = np.argsort(g, kind="stable")
    cw = np.cumsum(W[:, order], axis=1)
    cw /= cw[:, -1:]    # same normalisation as np.quantile NO ES NECESARIO ESTA LINEA YA QUE DAMOS PESOS QUE YA SUMAN 1
    var = g[order][np.argmax(cw >= p, axis=1)]
    cvar = var + (W * np.maximum(g[None, :] - var[:, None], 0.0)).sum(axis=1) / (1.0 - p)
    return var, cvar


# ========================
# Auxiliar: ActiveSetCG_B2
# ========================


def ActiveSetCG_B2(
    problem: BaseProblem,
    p: float,
    kappa: float,
    Omega: set | dict,
    warm: Any = None,
    max_iter: int = 100,
    log: Any = None,
    active_boost_samples: list[np.ndarray] | None = None,
    boost_probs: list[np.ndarray] | None = None,
    beta: set | None = None,
    tau: float = 0.0
) -> tuple[dict[str, Any], float, float, Iterable, int, np.ndarray, float, int, int]:
    """
    Same as ActiveSetCG, but in the bootstrap case only the samples in `beta` enter
    the master problem.

    Parameters
    ----------
    Omega : set or dict
        Nominal problem: set of scenarios. Bootstrap: dict {b: Omega_b} with one
        scenario set per sample in beta (a set is copied to every sample of beta).
    active_boost_samples, boost_probs : list
        ALL bootstrap samples and their weights.
    beta : set
        Indices of the bootstrap samples in the master problem. It is modified in
        place (new samples are added), so it is kept between calls.
    tau : float
        Tolerance of the test CVaR_b(x) > kappa + tau for samples out of beta.

    Returns
    -------
    Same as ActiveSetCG (Omega returned as dict {b: Omega_b} in the bootstrap case).
    H and CVaR are the maximum over ALL bootstrap samples.
    """
    # Nominal problem: nothing changes
    if active_boost_samples is None:
        return ActiveSetCG(problem, p, kappa, Omega, warm, max_iter, log)

    W = np.asarray(boost_probs)
    # One scenario set per sample of beta (copy, so the caller's sets are not modified)
    if isinstance(Omega, dict):
        Omega = {b: set(o) for b, o in Omega.items()}
    else:
        Omega = {b: set(Omega) for b in beta}
    r_total = 0

    while True:
        # (1) Solve the master with the samples in beta, each one with its own Omega_b
        idx = sorted(beta)
        warm, _, obj_r, Omega_list, r, g_r, _, nvars_r, ncons_r = ActiveSetCG(
            problem = problem,
            p = p,
            kappa = kappa,
            Omega = [Omega[b] for b in idx],        # dict -> list in the order of idx
            warm = warm,
            max_iter = max_iter,
            log = log,
            active_boost_samples = [active_boost_samples[b] for b in idx],
            boost_probs = [boost_probs[b] for b in idx]
        )
        Omega.update(zip(idx, Omega_list))          # list -> dict (updated Omega_b of each sample)
        r_total += r
        g_r = np.asarray(g_r, dtype=float)

        # (2) VaR / CVaR over ALL bootstrap samples
        var_all, cvar_all = _weighted_var_cvar_all(g_r, W, p)

        # (3) Samples out of beta whose CVaR constraint is violated
        violated = np.flatnonzero(cvar_all >= kappa)
        violated = [int(b) for b in violated[np.argsort(-cvar_all[violated])] if int(b) not in beta]

        if not violated:
            # x is optimal for the master with ALL samples
            H_r = float(var_all.max())
            cvar_r = float(cvar_all.max())
            return warm, H_r, obj_r, Omega, r_total, g_r, cvar_r, nvars_r, ncons_r
    
        # Add the violated samples: each one enters with ITS OWN tail
        # (weight >= 1-p, so its CVaR constraint is not empty in the master)
        # b_new = violated[0]
        for b_new in violated:
            print(f"ACTIVESET B2 ADDED BOOTSTRAP SAMPLE {b_new}", file=sys.stderr)
            beta.add(b_new)
            Omega[b_new] = _weighted_tail(g_r, W[b_new], p)
            if log is not None:
                log.info(f"B2: kappa = {kappa}, sample {b_new} added (CVaR - kappa = {cvar_all[b_new] - kappa:.3e}), |beta| = {len(beta)}.")


# ======================
# Main: CVaRCC_B2
# ======================


def CVaRCC_B2(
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
    boost_probs: list[np.ndarray] | None = None,
    beta: set | None = None
) -> dict[str, Any]:
    """
    CVaRCC of methods_dro.py using ActiveSetCG_B2.

    Differences with CVaRCC:
      - `beta`: bootstrap samples in the master problem. If it is empty, it starts
        with the sample of largest CVaR at `warm` (or at the deterministic solution).
      - The initial bracket accepts H(kappa_l) <= eps_h instead of H(kappa_l) <= 0
        (when kappa* = 0, H(0) can be +8.9e-16 by round-off).
      - `slope`, `nvars_safe` and `ncons_safe` are initialised before the loop.
    """

    if logger:
        log = get_logger("CVaRCC_B2", level="INFO")
        log.info("-"*50)
        log.info(f"Starting CVaRCC_B2 for problem: {problem.name.upper()}")
        log.info(f"Config: Unit-Slope: {unit_slope}, Active-Set: {AS}")
        log.info(f"p={p}, eps_h={eps_h}, eps_k={eps_k}, max_iter={max_iter}")
        log.info(f"Initial bracket: kappa_l={kappa_l}, kappa_u={kappa_u}")
        log.info(f"theta_min={theta_min}, warm_start={'Yes' if warm is not None else 'No'}")
        log.info("-"*50)

    # B2: first sample in the master = largest CVaR at the warm start
    if active_boost_samples is not None:
        if beta is None:
            beta = set()
        if not beta:
            x_seed = warm if warm is not None else problem.deterministic_avg()
            _, cvar_seed = _weighted_var_cvar_all(problem.eval_g(x_seed), boost_probs, p)
            beta.add(int(np.argmax(cvar_seed)))
        if logger:
            log.info(f"B2: initial samples in the master: {sorted(beta)}")

    # Fix scenarios used (ALL)
    if AS:
        warm = problem.deterministic_avg()
        g0 = problem.eval_g(warm)
        if active_boost_samples is not None:
            # One scenario set per sample in beta: its own weighted tail (weight >= 1-p: bounded master)
            Omega = {b: _weighted_tail(g0, boost_probs[b], p) for b in beta}
        else:
            sorted_scen = -np.sort(-g0)
            idx_m = np.argmax(np.cumsum(np.ones_like(g0)) / len(g0) >= 1-p)
            Omega = set(np.where(g0 >= sorted_scen[idx_m])[0])
    else:
        Omega = set(range(problem.ne if getattr(problem, "ne", None) is not None else problem.S))

    # Solve for lower bound
    x_kappa_l, H_l, obj_l, Omega_l, r_l, g_l, cvar_l, nvars_l, ncons_l = ActiveSetCG_B2(
        problem = problem,
        p = p,
        kappa = kappa_l,
        Omega = Omega,
        warm = warm,
        max_iter = 100,
        log = log if logger else None,
        active_boost_samples = active_boost_samples,
        boost_probs = boost_probs,
        beta = beta
    )

    # Solve for upper bound
    if kappa_u is None:
        kappa_u = 1.0
        x_kappa_u, H_u, obj_u, Omega_u, r_u, g_u, cvar_u, nvars_u, ncons_u = ActiveSetCG_B2(
            problem = problem,
            p = p,
            kappa = kappa_u,
            Omega = Omega_l,
            warm = warm,
            max_iter = 100,
            log = log if logger else None,
            active_boost_samples = active_boost_samples,
            boost_probs = boost_probs,
            beta = beta
        )
        while H_u <= 1e-6:
            if logger:
                log.info("")
            kappa_u = 2 * kappa_u
            x_kappa_u, H_u, obj_u, Omega_u, r_u, g_u, cvar_u, nvars_u, ncons_u = ActiveSetCG_B2(
                problem = problem,
                p = p,
                kappa = kappa_u,
                Omega = Omega_l,
                warm = warm,
                max_iter = 100,
                log = log if logger else None,
                active_boost_samples = active_boost_samples,
                boost_probs = boost_probs,
                beta = beta
            )
    else:
        x_kappa_u, H_u, obj_u, Omega_u, r_u, g_u, cvar_u, nvars_u, ncons_u = ActiveSetCG_B2(
            problem = problem,
            p = p,
            kappa = kappa_u,
            Omega = Omega_l,
            warm = warm,
            max_iter = 100,
            log = log if logger else None,
            active_boost_samples = active_boost_samples,
            boost_probs = boost_probs,
            beta = beta
        )

        # The given kappa_u is not guaranteed to be unsafe (see CVaRCC in methods_dro.py):
        # move the bracket up and expand it until H(kappa_u) > 0.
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
            x_kappa_u, H_u, obj_u, Omega_u, r_u, g_u, cvar_u, nvars_u, ncons_u = ActiveSetCG_B2(
                problem = problem,
                p = p,
                kappa = kappa_u,
                Omega = Omega_l,
                warm = x_kappa_l,
                max_iter = 100,
                log = log if logger else None,
                active_boost_samples = active_boost_samples,
                boost_probs = boost_probs,
                beta = beta
            )

    Omega = Omega_u

    if logger:
        log.info("Initial bracket:")
        log.info(f"    kappa_l={kappa_l:.7f}, H(kappa_l)={H_l:.7f}, cvar_l={cvar_l:.4f}, |Omega|={_size_Omega(Omega_l)}")
        log.info(f"    kappa_u={kappa_u:.7f}, H(kappa_u)={H_u:.7f}, cvar_u={cvar_u:.4f}, |Omega|={_size_Omega(Omega_u)}")

    # H(kappa_l) <= eps_h instead of H(kappa_l) <= 0: when kappa* = 0, H(0) = +8.9e-16 is round-off
    if H_l > eps_h or H_u <= 0:
        raise ValueError(f"Bounds must satisfy H(kappa_l) <= eps_h and H(kappa_u) > 0. H_l = {H_l}, H_u = {H_u}")

    # Update safe incumbent
    x_safe, kappa_safe, H_safe = x_kappa_l, kappa_l, H_l
    cvar_safe, g_safe, obj_safe = cvar_l, g_l, obj_l
    nvars_safe, ncons_safe = nvars_l, ncons_l
    slope = float('nan')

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

        Omega_trial = _union_Omega(Omega_l, Omega_u) if AS else Omega
        x_kappa_trial, H_trial, obj_trial, Omega_trial, r_trial, g_trial, cvar_trial, nvars_trial, ncons_trial = ActiveSetCG_B2(
            problem = problem,
            p = p,
            kappa = kappa_trial,
            Omega = Omega_trial,
            warm = x_kappa_c,
            max_iter = 100,
            log = log if logger else None,
            active_boost_samples = active_boost_samples,
            boost_probs = boost_probs,
            beta = beta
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
            Omega_trial = _union_Omega(Omega_l, Omega_u) if AS else Omega

            # Solve Master
            x_kappa_trial, H_trial, obj_trial, Omega_trial, r_trial, g_trial, cvar_trial, nvars_trial, ncons_trial = ActiveSetCG_B2(
                problem = problem,
                p = p,
                kappa = kappa_trial,
                Omega = Omega_trial,
                warm = warm,
                max_iter = 100,
                log = log if logger else None,
                active_boost_samples = active_boost_samples,
                boost_probs = boost_probs,
                beta = beta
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


####################
# DRO CON GENERACIÓN DE MUESTRAS BOOTSTRAP (B2)
####################

def DRO_CVaRCC_B2(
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

    rep = CVaRCC_B2(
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
    all_idx_bootstrap_probs = []

    for B in range(B_max):
        # Same samples as np.random.seed(B); np.random.choice(...), without changing the global seed
        bootstrap_idx = np.random.RandomState(B).choice(ne, size=ne, replace=True, p=probabilities)
        all_idx_bootstrap_sample.append(bootstrap_idx)
        all_idx_bootstrap_probs.append(np.bincount(bootstrap_idx, minlength=ne)/ne)

    beta = set()    # Bootstrap samples that enter the master problem (filled by CVaRCC_B2)

    rep = CVaRCC_B2(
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
        warm=warm,              # Solución nominal: se usa para elegir la primera muestra de beta
        logger=logger,
        active_boost_samples = all_idx_bootstrap_sample,
        boost_probs = all_idx_bootstrap_probs,
        beta = beta
    )


    # Losses of the current design over the full scenario set
    g_cur = problem.eval_g({"x1": rep["x1"], "x2": rep["x2"]})

    # VaR / CVaR of ALL bootstrap samples (not only the ones in beta)
    H_signals_B, cvars_B = _weighted_var_cvar_all(g_cur, np.asarray(all_idx_bootstrap_probs), p)

    if np.all(H_signals_B <= eps_h):
        print("    ALL BOOST SAMPLES SATISFY THE CHANCE CONSTRAINT", file=sys.stderr)
    else:
        cuales = np.where(H_signals_B > eps_h)[0]
        print(f"    Bootstrap samples {cuales} do not satisfy the chance constraint. H_signals_B = {H_signals_B[cuales]}", file=sys.stderr)

    print(f" NUMBER OF BOOTSTRAP SAMPLES IN THE MASTER: {len(beta)} of {B_max}", file=sys.stderr)
    print(f" Bootstrap samples added: {sorted(beta)}", file=sys.stderr)
    print(f" max CVaR_b - kappa (all samples): {cvars_B.max() - rep['kappa']:.3e}", file=sys.stderr)
    print(f"Dominant Quantile sample: {int(np.argmax(H_signals_B))}", file=sys.stderr)
    print(f"Dominant CVaR sample: {int(np.argmax(cvars_B))}", file=sys.stderr)

    return {
        "fobj": rep.get("fobj",""),
        "x1":   rep.get("x1",""),
        "x2":   rep.get("x2",""),
        "H": rep.get("H", ""),
        "CVaR": rep.get("CVaR",""),
        "slope": float('nan'),
        "iters": rep.get("iters", ""),
        "nvars": rep.get("nvars", ""),
        "ncons": rep.get("ncons", ""),
        "CC_prob": rep.get("CC_prob", ""),
        "kappa": rep.get("kappa", ""),
        "VaR":  rep.get("VaR",""),
        "Status": rep.get("Status", ""),
        "MIPGap": rep.get("MIPGap", ""),
        "ObjBound": rep.get("ObjBound", ""),
        "H_signals_B": H_signals_B.tolist(),
        "beta": sorted(beta),
        "n_beta": len(beta)
    }
