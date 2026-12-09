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
# 1. CVaRCC                 -> Methodology 1: CVaRCC (nominal problem). With bootstrap
#                              samples it solves the bootstrap DRO problem.
# 2. methodology_5_saa      -> Methodology 5: Sample Average Approximation
# 3. DRO_CVaRCC             -> Bootstrap DRO. all_samples=False: active bootstrap
#                              samples (iterative); all_samples=True: all samples at once.
#    DRO_CVaRCC3            -> DRO_CVaRCC(..., all_samples=True)
# 4. WassDRO_CVaRCC         -> Wasserstein DRO
#
# Auxiliary: ActiveSetCG    -> active set of scenarios (one Omega per bootstrap sample)
#            ActiveSampleCG -> active set of bootstrap samples (calls ActiveSetCG)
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


def _weighted_var_cvar_all(g: np.ndarray, W: np.ndarray, p: float) -> tuple[np.ndarray, np.ndarray]:
    """
    VaR and CVaR of the losses g under every row of W (one row per bootstrap sample).
    Same values as calling _weighted_var_cvar row by row, but g is sorted only once.
    """
    g = np.asarray(g, dtype=float)
    W = np.atleast_2d(np.asarray(W, dtype=float))
    order = np.argsort(g, kind="stable")
    cw = np.cumsum(W[:, order], axis=1)
    cw /= cw[:, -1:]    # same normalisation as np.quantile NO ES NECESARIO ESTA LINEA YA QUE DAMOS PESOS QUE YA SUMAN 1
    var = g[order][np.argmax(cw >= p, axis=1)]
    cvar = var + (W * np.maximum(g[None, :] - var[:, None], 0.0)).sum(axis=1) / (1.0 - p)
    return var, cvar


# ==========================================================
# Auxiliar: Omega as a set, a list of sets or a dict {b: set}
# ==========================================================
# - set           : nominal problem, or one scenario set shared by every bootstrap sample.
# - list of sets  : one scenario set per bootstrap sample passed to the master (same order).
# - dict {b: set} : one scenario set per bootstrap sample, keyed by the sample index b
#                   (used by ActiveSampleCG / CVaRCC, where the samples in the master change).


def _union_Omega(O1, O2):
    """Union of two scenario sets of the same type (set, list of sets or dict {b: set})."""
    if isinstance(O1, dict):
        return {b: set(O1.get(b, set())) | set(O2.get(b, set())) for b in set(O1) | set(O2)}
    if isinstance(O1, list):
        return [set(a) | set(b) for a, b in zip(O1, O2)]
    return set(O1) | set(O2)


def _size_Omega(O) -> int:
    """Total number of (sample, scenario) pairs in Omega (number of scenarios if it is a set)."""
    if isinstance(O, dict):
        return sum(len(o) for o in O.values())
    if isinstance(O, list):
        return sum(len(o) for o in O)
    return len(O)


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
    boost_samples: list[np.ndarray] | None = None,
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
    Omega : Iterable[int] or list of sets
        Initial set of scenarios to consider. With bootstrap samples it can be a list
        with one set per sample (same order as boost_samples): then only the
        violated samples receive scenarios, each one its own tail.
    warm : Any, optional
        Warm-start, by default None
    max_iter : int, optional
        Maximum number of iterations, by default 100
    log : Any, optional
        log, by default None
    boost_samples : list[np.ndarray], optional
        List of all bootstrap samples, by default None
    boost_probs : list[np.ndarray], optional
        List of all bootstrap probabilities, by default None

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
    warm = dict(warm) if warm is not None else None

    if log is not None:
        log.info(f"Active set method: kappa = {kappa}, p = {p}, max_iter = {max_iter}.")

    if boost_samples is not None:
        use_boostMaster = True
    else:
        use_boostMaster = False

    # One Omega per bootstrap sample if a list is given; otherwise a single set
    per_sample = use_boostMaster and isinstance(Omega, (list, tuple))
    Omega = [set(o) for o in Omega] if per_sample else set(Omega)

    cvar_tol = 1e-6

    # Apply active set method
    r = 0
    while r < max_iter:
        r += 1
        if log is not None:
            log.info(f"AS-Iter {r}: Active scen {_size_Omega(Omega)} of {ne_problem} scenarios.")
        # g_r is the losses over the full scenario set
        if use_boostMaster:
            # The CVaR returned by SolveMasterBootstrap is computed only over Omega (restricted master),
            # so it is <= kappa by construction and cannot be used to certify the full CVaR constraint.
            warm, obj_r, g_r, _, _, nvars_r, ncons_r = problem.SolveMasterBootstrap(Omega, kappa, p, warm, boost_samples, boost_probs)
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
            if use_boostMaster and per_sample:
                # One Omega per sample: only the violated samples receive scenarios,
                # each one the tail of ITS OWN weights at the current x
                subset = True
                for i, (w_b, (_, cvar_b)) in enumerate(zip(boost_probs, var_cvar_b)):
                    if cvar_b > kappa:
                        tail_b = _weighted_tail(g_r, w_b, p)
                        subset = subset and tail_b.issubset(Omega[i])
                        Omega[i].update(tail_b)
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

    if per_sample:
        # Full support of each bootstrap sample (scenarios with positive weight)
        Omega = [set(np.flatnonzero(np.asarray(w_b) > 0).tolist()) for w_b in boost_probs]
    else:
        Omega = set(_all_indices(problem))
    if use_boostMaster:
        warm, obj_r, g_r, _, _, nvars_r, ncons_r = problem.SolveMasterBootstrap(Omega, kappa, p, warm, boost_samples, boost_probs)
        g_r = np.asarray(g_r, dtype=float)
        var_cvar_b = [_weighted_var_cvar(g_r, w_b, p) for w_b in boost_probs]
        H_r = max(v for v, _ in var_cvar_b)
        cvar_r = max(c for _, c in var_cvar_b)
    else:
        warm, _, obj_r, g_r, nvars_r, ncons_r = problem.SolveMaster(Omega, kappa, p, warm=warm)
        eta_r, cvar_r = VarCvarLPCache(ne_problem, p).solve(g_r)
        H_r = np.quantile(g_r, p, method="inverted_cdf")
    return warm, H_r, obj_r, Omega, r, g_r, cvar_r, nvars_r, ncons_r


def WassActiveSetCG(
    problem: BaseProblem,
    p: float,
    kappa: float,
    Omega: Iterable[int],
    D: np.ndarray,
    epsilon: float,
    warm: Any = None,
    max_iter: int = 100,
    log: Any = None,
    samples: np.ndarray | list | None = None,
    probs: np.ndarray | None = None,
    cvar_tol: float = 1e-6
) -> tuple[dict[str, Any], float, float, set[int], int, np.ndarray, float, int, int]:
    """
    Inner loop of the active set for the Wasserstein DRO subproblem (P_kappa^W)

    For a fixed kappa it solves the reduced problem (P_{kappa,Omega}^W): excesses u_s
    only for s in Omega, links z_r >= u_s - lambda*d_rs for EVERY origin r and s in Omega, and
    the original weights p_r (without renormalisation). It is a relaxation of (P_kappa^W), so:
        - if the full worst-case CVaR at x_Omega is <= kappa, x_Omega is optimal for (P_kappa^W);
        - otherwise the worst-case tail T^W(x_Omega) has a scenario out of Omega: add it and repeat.
    The oracle (worst-case CVaR and T^W) is the 1-D search, see _wass_worst_cvar.

    Parameters
    ----------
    problem : BaseProblem
        Problem to solve. SolveMaster must accept epsilon, D and samples (Wasserstein master).
    p : float
        Chance-constraint probability level, must be in (0,1)
    kappa : float
        Budget of the worst-case CVaR constraint
    Omega : Iterable[int]
        Initial active set (local indices 0..S-1, same order as D). Its nominal mass must
        exceed 1-p, otherwise the reduced CVaR constraint is vacuous (see _wass_initial_Omega).
    D : np.ndarray
        (S, S) distance matrix between the scenarios
    epsilon : float
        Radius of the Wasserstein ball
    warm : Any, optional
        Warm-start, by default None
    max_iter : int, optional
        Maximum number of active-set iterations, by default 100
    log : Any, optional
        log, by default None
    samples : array-like, optional
        Scenarios used (e.g. training sample in cross-validation), by default all
    probs : np.ndarray, optional
        Nominal weights p_r, by default uniform 1/S
    cvar_tol : float, optional
        Tolerance of the test q^W(x_Omega) <= kappa, by default 1e-6

    Returns
    -------
    warm : Dict[str, Any]
        Solution x_Omega of the last reduced problem
    eta : float
        VaR level eta of the last reduced problem
    obj : float
        Objective function value
    Omega : set[int]
        Final active set
    r : int
        Number of active-set iterations (reduced problems solved)
    g : np.ndarray
        Losses of ALL the scenarios at the solution
    cvar : float
        Worst-case CVaR q^W_p(x) of the solution over the full ball
    nvars, ncons : int
        Number of variables / constraints of the last reduced problem
    """
    S = D.shape[0]
    Omega = {int(s) for s in Omega}
    warm = dict(warm) if warm is not None else None

    r = 0
    while r < max_iter:
        r += 1
        # Reduced problem over Omega -> x_Omega
        warm, eta_r, obj_r, g_r, nvars_r, ncons_r = problem.SolveMaster(
            Omega, kappa, p, warm=warm, epsilon=epsilon, D=D, samples=samples)
        g_r = np.asarray(g_r, dtype=float).ravel()

        # Oracle over ALL the scenarios: worst-case CVaR and worst-case tail T^W(x_Omega)
        cvar_r, lam_r, tail_r = _wass_worst_cvar(g_r, p, epsilon, D, probs)
        new_scen = tail_r - Omega
        if log is not None:
            log.info(
                f"WassAS-Iter {r}: |Omega| = {len(Omega)} of {S}, worst-case CVaR = {cvar_r:.8f}, "
                f"kappa = {kappa}, lambda* = {lam_r:.6g}, |T^W| = {len(tail_r)}, new = {len(new_scen)}."
            )

        # Full constraint satisfied (or Omega already full): x_Omega is optimal for (P_kappa^W)
        if cvar_r <= kappa + cvar_tol or len(Omega) == S:
            return warm, eta_r, obj_r, Omega, r, g_r, cvar_r, nvars_r, ncons_r

        if not new_scen:
            # Impossible in exact arithmetic: T^W in Omega => reduced = full worst-case CVaR <= kappa
            if log is not None:
                log.info(f"         Numerical stagnation: T^W already in Omega, CVaR - kappa = {cvar_r - kappa:.3e}. Use all.")
            break
        # Update Omega if any new scenario is found in the worst-case tail T^W(x_Omega)
        Omega |= new_scen

    # Fallback: full problem
    Omega = set(range(S))
    warm, eta_r, obj_r, g_r, nvars_r, ncons_r = problem.SolveMaster(
        Omega, kappa, p, warm=warm, epsilon=epsilon, D=D, samples=samples)
    g_r = np.asarray(g_r, dtype=float).ravel()
    cvar_r, _, _ = _wass_worst_cvar(g_r, p, epsilon, D, probs)
    return warm, eta_r, obj_r, Omega, r, g_r, cvar_r, nvars_r, ncons_r


# =========================
# Auxiliar: ActiveSampleCG
# =========================


def ActiveSampleCG(
    problem: BaseProblem,
    p: float,
    kappa: float,
    Omega: set | dict,
    warm: Any = None,
    max_iter: int = 100,
    log: Any = None,
    boost_samples: list[np.ndarray] | None = None,
    boost_probs: list[np.ndarray] | None = None,
    beta: set | None = None,
    tau: float = 0.0
) -> tuple[dict[str, Any], float, float, Iterable, int, np.ndarray, float, int, int]:
    """
    Active set of bootstrap samples on top of ActiveSetCG (same inputs/outputs).
    Only the samples in `beta` enter the master problem, but CVaR and H are evaluated
    over ALL bootstrap samples. Samples out of beta whose CVaR constraint is violated
    are added to beta (each one with its own tail) and the master is solved again.
    Without bootstrap samples it is ActiveSetCG.

    Parameters
    ----------
    Omega : set or dict
        Nominal problem: set of scenarios. Bootstrap: dict {b: Omega_b} with one
        scenario set per sample in beta (a set is copied to every sample of beta).
    boost_samples, boost_probs : list
        ALL bootstrap samples and their weights.
    beta : set
        Indices of the bootstrap samples in the master problem. It is modified in
        place (new samples are added), so it is kept between calls. If it contains
        all the samples, no sample is added (all samples at once).
    tau : float
        Tolerance of the test CVaR_b(x) > kappa + tau for samples out of beta.

    Returns
    -------
    Same as ActiveSetCG (Omega returned as dict {b: Omega_b} in the bootstrap case).
    H and CVaR are the maximum over ALL bootstrap samples.
    """
    # Nominal problem: nothing changes
    if boost_samples is None:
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
            boost_samples = [boost_samples[b] for b in idx],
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
            print(f"ACTIVE SAMPLES: ADDED BOOTSTRAP SAMPLE {b_new}", file=sys.stderr)
            beta.add(b_new)
            Omega[b_new] = _weighted_tail(g_r, W[b_new], p)
            if log is not None:
                log.info(f"Active samples: kappa = {kappa}, sample {b_new} added (CVaR - kappa = {cvar_all[b_new] - kappa:.3e}), |beta| = {len(beta)}.")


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
    boost_samples: list[np.ndarray] | None = None,
    boost_probs: list[np.ndarray] | None = None,
    beta: set | None = None
) -> dict[str, Any]:
    """
    Solves the Chance-Constratint Optimization problem based on the
    CVaR-Calibrated path approach of *PAPER* developed by V. Collado,
    P. Díaz-Cachinero and R. Mínguez (2026).

    Without bootstrap samples it is the original CVaRCC (nominal problem). With
    bootstrap samples (boost_samples, boost_probs) it solves the bootstrap DRO
    problem: only the samples in `beta` enter the master problem (ActiveSampleCG),
    but CVaR and H are always evaluated over ALL bootstrap samples.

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
        Warm-start solution, by default None. With bootstrap samples and an empty
        `beta`, the first sample of beta is the one with the largest CVaR at `warm`
        (or at the deterministic solution if warm is None).
    logger : bool, optional
        Whether to log the solutions, by default True
    boost_samples, boost_probs : list, optional
        ALL bootstrap samples and their weights. None: nominal problem.
    beta : set, optional
        Bootstrap samples in the master problem (modified in place).
        None or empty: active bootstrap samples (one sample at the start, the
        violated ones are added). All the indices: all samples at once.

    Returns
    -------
    Dict[str, Any]
        Dictionary with the solution information

    Raises
    ------
    ValueError
        If the initial bracket does not satisfy H(kappa_l) <= eps_h and H(kappa_u) > 0
        (H(kappa_l) <= eps_h instead of <= 0: when kappa* = 0, H(0) can be +8.9e-16 by round-off)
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

    # Active bootstrap samples: if beta is empty, the first sample is the one with the largest CVaR at the warm start
    if boost_samples is not None:
        if beta is None:
            beta = set()
        if not beta:
            x_seed = warm if warm is not None else problem.deterministic_avg()
            _, cvar_seed = _weighted_var_cvar_all(problem.eval_g(x_seed), boost_probs, p)
            beta.add(int(np.argmax(cvar_seed)))
        if logger:
            log.info(f"Initial bootstrap samples in the master: {len(beta)} -> {sorted(beta)[:20]}")

    # Fix scenarios used (ALL)
    if AS:
        warm = problem.deterministic_avg()
        g0 = problem.eval_g(warm)
        if boost_samples is not None:
            # One scenario set per sample in beta: its own weighted tail (weight >= 1-p: bounded master)
            Omega = {b: _weighted_tail(g0, boost_probs[b], p) for b in beta}
        else:
            sorted_scen = -np.sort(-g0)
            idx_m = np.argmax(np.cumsum(np.ones_like(g0)) / len(g0) >= 1-p)
            Omega = set(np.where(g0 >= sorted_scen[idx_m])[0])
    else:
        Omega = set(_all_indices(problem))

    # Solve for lower bound
    x_kappa_l, H_l, obj_l, Omega_l, r_l, g_l, cvar_l, nvars_l, ncons_l = ActiveSampleCG(
        problem = problem,
        p = p,
        kappa = kappa_l,
        Omega = Omega,
        warm = warm,
        max_iter = 100,
        log = log if logger else None,
        boost_samples = boost_samples,
        boost_probs = boost_probs,
        beta = beta
    )

    # Solve for upper bound
    if kappa_u is None:
        kappa_u = 1.0
        x_kappa_u, H_u, obj_u, Omega_u, r_u, g_u, cvar_u, nvars_u, ncons_u = ActiveSampleCG(
            problem = problem,
            p = p,
            kappa = kappa_u,
            Omega = Omega_l,
            warm = warm,
            max_iter = 100,
            log = log if logger else None,
            boost_samples = boost_samples,
            boost_probs = boost_probs,
            beta = beta
        )
        while H_u <= 1e-6:
            if logger:
                log.info("")
            kappa_u = 2 * kappa_u
            x_kappa_u, H_u, obj_u, Omega_u, r_u, g_u, cvar_u, nvars_u, ncons_u = ActiveSampleCG(
                problem = problem,
                p = p,
                kappa = kappa_u,
                Omega = Omega_l,
                warm = warm,
                max_iter = 100,
                log = log if logger else None,
                boost_samples = boost_samples,
                boost_probs = boost_probs,
                beta = beta
            )
    else:
        x_kappa_u, H_u, obj_u, Omega_u, r_u, g_u, cvar_u, nvars_u, ncons_u = ActiveSampleCG(
            problem = problem,
            p = p,
            kappa = kappa_u,
            Omega = Omega_l,
            warm = warm,
            max_iter = 100,
            log = log if logger else None,
            boost_samples = boost_samples,
            boost_probs = boost_probs,
            beta = beta
        )

        # The given kappa_u is not guaranteed to be unsafe. E.g. in the bootstrap problem, re-solving at the
        # nominal kappa* with the CVaR constraints of the bootstrap samples gives a more conservative design
        # that may already satisfy every sample, so H(kappa*) <= 0. In that case kappa_u is a safe
        # endpoint: move the bracket up and expand it until H(kappa_u) > 0.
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
            x_kappa_u, H_u, obj_u, Omega_u, r_u, g_u, cvar_u, nvars_u, ncons_u = ActiveSampleCG(
                problem = problem,
                p = p,
                kappa = kappa_u,
                Omega = Omega_l,
                warm = x_kappa_l,
                max_iter = 100,
                log = log if logger else None,
                boost_samples = boost_samples,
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
        x_kappa_trial, H_trial, obj_trial, Omega_trial, r_trial, g_trial, cvar_trial, nvars_trial, ncons_trial = ActiveSampleCG(
            problem = problem,
            p = p,
            kappa = kappa_trial,
            Omega = Omega_trial,
            warm = x_kappa_c,
            max_iter = 100,
            log = log if logger else None,
            boost_samples = boost_samples,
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
            x_kappa_trial, H_trial, obj_trial, Omega_trial, r_trial, g_trial, cvar_trial, nvars_trial, ncons_trial = ActiveSampleCG(
                problem = problem,
                p = p,
                kappa = kappa_trial,
                Omega = Omega_trial,
                warm = warm,
                max_iter = 100,
                log = log if logger else None,
                boost_samples = boost_samples,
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

####################
# DRO con muestras bootstrap: iterativo (muestras activas) o todas a la vez
####################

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
    probabilities = None,   # EN CASO DE QUE LAS PROBABILIDADES NO SEAN UNIFORMES
    all_samples: bool = False
) -> dict[str, Any]:
    """
    Bootstrap DRO chance-constrained problem: VaR_b(x) <= 0 for the B_max bootstrap
    samples, solved with the CVaR-calibrated path (CVaRCC).

    all_samples : bool
        False -> active bootstrap samples (iterative): the master starts with the sample
                 of largest CVaR at the nominal solution and only the violated samples
                 are added (ActiveSampleCG).
        True  -> all the B_max bootstrap samples in the master from the start.
        Both options give the same solution; with False the master is much smaller.
    """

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
    all_idx_bootstrap_probs = []

    for B in range(B_max):
        # Same samples as np.random.seed(B); np.random.choice(...), without changing the global seed
        bootstrap_idx = np.random.RandomState(B).choice(ne, size=ne, replace=True, p=probabilities)
        all_idx_bootstrap_sample.append(bootstrap_idx)
        all_idx_bootstrap_probs.append(np.bincount(bootstrap_idx, minlength=ne)/ne)

    # Bootstrap samples that enter the master problem: all of them, or the active ones (filled by CVaRCC)
    beta = set(range(B_max)) if all_samples else set()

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
        warm=warm,              # Solución nominal: se usa para elegir la primera muestra de beta (all_samples=False)
        logger=logger,
        boost_samples = all_idx_bootstrap_sample,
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


####################
# DRO METIENDO TODAS LAS MUESTRAS BOOTSTRAP A LA VEZ
####################

def DRO_CVaRCC3(*args, **kwargs) -> dict[str, Any]:
    """All the bootstrap samples in the master at once: DRO_CVaRCC(..., all_samples=True)."""
    kwargs["all_samples"] = True
    return DRO_CVaRCC(*args, **kwargs)


####################
# Auxiliar functions for DRO using Wasserstein distance
####################


def _phi(
        losses: np.ndarray, probs: np.ndarray,
        epsilon: float, D: np.ndarray,
        t: float = 0) -> float:
    """phi(t) = sup_{Q in B_eps} Q[L > t]  (ecuación 12)."""
    F = losses > t
    if not F.any():          # no hay a dónde mover masa
        return 0.0
    out = ~F
    base = probs[F].sum()
    if not out.any():
        return 1.0

    delta = D[np.ix_(out, F)].min(axis=1)   # δ_r para r ∉ F
    m = probs[out]

    # Knapsack fraccional greedy: primero los más cercanos a F
    order = np.argsort(delta, kind="stable")
    delta, m = delta[order], m[order]
    cum_cost = np.cumsum(delta * m)

    k = np.searchsorted(cum_cost, epsilon, side="right")  # nº de escenarios movidos enteros
    moved = m[:k].sum()
    if k < len(m):                                         # movimiento parcial del siguiente
        rem = epsilon - (cum_cost[k - 1] if k > 0 else 0.0)
        moved += rem / delta[k]                            # delta[k] > 0 aquí
    return min(base + moved, 1.0)

def _compute_H(
        problem: BaseProblem, x: dict[str, Any], p: float,
        epsilon: float, D: np.ndarray,
        feasibility_only: bool = False,
        samples: np.ndarray | list | None = None) -> float:
    if samples is None:
        ne = getattr(problem, "ne", None) or getattr(problem, "S", None)
    else:
        ne = len(samples)
    losses = np.asarray(problem.eval_g(x, samples), dtype=float).ravel()
    if losses.shape != (ne,):
        raise ValueError(f"losses shape mismatch: expected ({ne},), got {losses.shape}")
    probs = np.full(ne, 1.0 / ne)

    if feasibility_only:                       # basta con φ(0) ≤ 1 - p
        return _phi(losses,probs, epsilon, D, 0.0) <= 1 - p

    # Peor cuantil: menor t entre las pérdidas con φ(t) ≤ 1 - p (φ es decreciente)
    ts = np.unique(losses)                     # ordenadas
    lo, hi = 0, len(ts) - 1                    # φ(ts[-1]) = 0, así que hi siempre cumple
    while lo < hi:
        mid = (lo + hi) // 2
        if _phi(losses, probs, epsilon, D, ts[mid]) <= 1 - p:
            hi = mid
        else:
            lo = mid + 1
    return ts[lo]


def _wass_worst_cvar(
        losses: np.ndarray, p: float, epsilon: float, D: np.ndarray,
        probs: np.ndarray | None = None,
        tol: float = 1e-12, max_iter: int = 200) -> tuple[float, float, set[int]]:
    """
    Oracle of the active set (Section 7): worst-case CVaR over the fixed-support Wasserstein
    ball and worst-case tail T^W, with a 1-D search instead of the LP (14):

        q^W_p(x) = min_{lam >= 0} G(lam),  G(lam) = eps*lam/(1-p) + CVaR_p(v(lam))   (16)
        v_r(lam) = max_s {L_s - lam*d_rs}                                            (15)

    G is convex and piecewise linear, so it is minimised exactly with a 1-D cutting plane:
    the supporting lines at the ends of a bracket [lo, hi] with G'(lo) < 0 < G'(hi) meet at a
    point that is evaluated next (bisection if the bracket does not halve). The gap between the
    best value and the minimum of the two lines certifies the result, and it closes in a few
    evaluations once the point hits the kink lambda*.

    Only the destinations C = {s : L_s >= VaR_p(L)} are needed. Every origin r of the CVaR tail
    of v has v_r >= VaR_p(v) >= VaR_p(L) (v >= L, since staying is allowed), so its best
    destination has L_s >= v_r >= VaR_p(L); the other origins do not change the CVaR. Each
    evaluation of G costs O(S*|C|), with |C| ~ (1-p)*S, instead of O(S^2).

    Parameters
    ----------
    losses : np.ndarray
        Losses L_s(x) of ALL the scenarios
    p : float
        Probability level
    epsilon : float
        Radius of the Wasserstein ball (epsilon <= 0: nominal CVaR and tail)
    D : np.ndarray
        (S, S) distance matrix (zero diagonal)
    probs : np.ndarray, optional
        Nominal weights p_r, by default uniform 1/S

    Returns
    -------
    cvar_w : float
        Worst-case CVaR q^W_p(x)
    lam : float
        Optimal price lambda* of the transportation budget (inf if epsilon <= 0)
    tail : set[int]
        Worst-case tail T^W(x): best destinations s*(r) of the origins r in the CVaR tail of
        v(lambda*). The optimal plan mixes the plans at both sides of the kink lambda*
        (e.g. scenario 8.5 in Table 5), so ties are kept and the tails at lambda* -/+ delta
        are merged: T^W contains the support of pi*.
    """
    L = np.asarray(losses, dtype=float).ravel()
    S = L.size
    w = np.full(S, 1.0 / S) if probs is None else np.asarray(probs, dtype=float).ravel()
    a = 1.0 - p
    tie = 1e-9 * (1.0 + float(np.abs(L).max()))

    # Nominal case: no probability can be moved
    if epsilon <= 0:
        _, cvar = _weighted_var_cvar(L, w, p)
        return cvar, np.inf, _weighted_tail(L, w, p)

    # Candidate destinations (see docstring)
    var_L = float(np.quantile(L, p, method="inverted_cdf", weights=w))
    C = np.flatnonzero(L >= var_L - tie)
    LC, DC = L[C], np.asarray(D, dtype=float)[:, C]
    rows = np.arange(S)

    def _upgrade(lam):
        """M[r, c] = L_C[c] - lam*d_{r,C[c]}, upgraded losses v_r (staying included) and distance moved."""
        M = LC[None, :] - lam * DC
        j = M.argmax(axis=1)
        v, dist = M[rows, j], DC[rows, j]
        stay = L >= v
        return M, np.where(stay, L, v), np.where(stay, 0.0, dist)

    def _cvar_weights(v):
        """Weights pi of the nominal CVaR of v (largest first, sum 1-p, pi <= w) and VaR of v."""
        order = np.argsort(-v, kind="stable")
        cw = np.cumsum(w[order])
        k = min(int(np.searchsorted(cw, a - 1e-12)), S - 1)
        pi = np.zeros(S)
        pi[order[:k]] = w[order[:k]]
        pi[order[k]] = a - (cw[k - 1] if k > 0 else 0.0)
        return pi, v[order[k]]

    def _G(lam):
        """G(lam) and a subgradient (eps - sum_r pi_r d_{r,s*(r)}) / (1-p)."""
        _, v, dist = _upgrade(lam)
        pi, _ = _cvar_weights(v)
        return (epsilon * lam + pi @ v) / a, (epsilon - pi @ dist) / a

    def _tail(lam):
        M, v, _ = _upgrade(lam)
        pi, var_v = _cvar_weights(v)
        R = np.flatnonzero((pi > 0) | (v >= var_v - tie))     # tail origins (VaR ties included)
        _, c_idx = np.nonzero(M[R] >= v[R, None] - tie)       # all their best destinations (ties)
        dest = set(C[c_idx].tolist())
        dest.update(R[L[R] >= v[R] - tie].tolist())           # origins that (may) stay
        return dest

    # For lam > lam_max no origin moves (v = L) and G grows with slope eps/(1-p)
    with np.errstate(divide="ignore", invalid="ignore"):
        lam_max = max(float(np.where(DC > 0, (LC[None, :] - L[:, None]) / DC, -np.inf).max()), 0.0)

    lo = 0.0
    G_lo, s_lo = _G(lo)
    best_G, lam = G_lo, lo
    if s_lo < 0:                                  # otherwise lambda* = 0: the budget is not binding
        hi = 2.0 * lam_max if lam_max > 0 else 1.0
        G_hi, s_hi = _G(hi)
        while s_hi <= 0:                          # safeguard, not expected
            hi *= 2.0
            G_hi, s_hi = _G(hi)
        if G_hi < best_G:
            best_G, lam = G_hi, hi
        bisect = False
        for _ in range(max_iter):
            lam_x = (G_hi - G_lo + s_lo * lo - s_hi * hi) / (s_lo - s_hi)   # supporting lines meet
            lower = G_lo + s_lo * (lam_x - lo)                              # lower bound of min G
            if best_G - lower <= tol * (1.0 + abs(best_G)) or hi - lo <= tol * (1.0 + hi):
                break
            if bisect or not lo < lam_x < hi:
                lam_x = 0.5 * (lo + hi)
            G_x, s_x = _G(lam_x)
            if G_x < best_G:
                best_G, lam = G_x, lam_x
            width = hi - lo
            if s_x > 0:
                hi, G_hi, s_hi = lam_x, G_x, s_x
            elif s_x < 0:
                lo, G_lo, s_lo = lam_x, G_x, s_x
            else:                                 # 0 is a subgradient: lam_x is optimal
                break
            bisect = hi - lo > 0.5 * width

    delta = 1e-7 * (1.0 + lam)
    tail = _tail(lam) | _tail(max(lam - delta, 0.0)) | _tail(lam + delta)
    return float(best_G), float(lam), tail


def _wass_initial_Omega(
        losses: np.ndarray, p: float, epsilon: float, D: np.ndarray,
        probs: np.ndarray | None = None) -> set[int]:
    """
    Initial active set (Section 7): Omega_0 = T^W(x_0), completed with the scenarios of largest
    loss at x_0 until its nominal mass exceeds 1-p. Otherwise the CVaR tail of the reduced problem
    could be filled with omitted scenarios (zero excess) and eta could decrease without limit.
    """
    L = np.asarray(losses, dtype=float).ravel()
    w = np.full(L.size, 1.0 / L.size) if probs is None else np.asarray(probs, dtype=float).ravel()
    _, _, Omega = _wass_worst_cvar(L, p, epsilon, D, w)
    mass = float(w[list(Omega)].sum())
    for s in np.argsort(-L, kind="stable"):
        if mass > (1.0 - p) + 1e-9:
            break
        if int(s) not in Omega:
            Omega.add(int(s))
            mass += w[s]
    return Omega


def WassDRO_CVaRCC(
    problem: BaseProblem,
    p: float,
    eps_h: float = 1e-6,
    eps_k: float = 1e-6,
    kappa_l: float = 0.0,
    kappa_u: float | None = None,
    unit_slope: bool = True,
    AS: bool = False, # Active set of Section 7 (WassActiveSetCG)
    theta_min: float = 1e-3,
    max_iter: int = 50,
    warm: Any = None,
    logger: bool = True,
    epsilon: float = 0.0, # WASSERSTEIN DRO RADIUS
    norm: float = 2, # NORM FOR WASSERSTEIN DISTANCE
    train_samples: np.ndarray | list | None = None, # Train samples in case we need to use for Cross-Validation
    boost_samples: list[np.ndarray] | None = None,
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
        Whether to solve each (P_kappa^W) with the active set of Section 7 (WassActiveSetCG):
        reduced problems over Omega, certified with the worst-case CVaR oracle over all the
        scenarios, and Omega kept from one kappa to the next. By default False (full problem).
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

    # Distance matrix (computed once, in the space of xi) and nominal weights
    D = problem.compute_distances(norm=norm, samples=train_samples)
    S = D.shape[0]
    probs = np.full(S, 1.0 / S)

    # Active set (Section 7): Omega_0 = T^W(x_0) at the deterministic solution, completed until its
    # nominal mass exceeds 1-p. Without active set Omega is the full set: (P_kappa^W) is solved directly.
    if AS:
        warm = problem.deterministic_avg() if train_samples is None else problem.deterministic_avg(sample=train_samples)
        g0 = problem.eval_g(warm, train_samples)
        Omega = _wass_initial_Omega(g0, p, epsilon, D, probs)
        if logger:
            log.info(f"Active set: |Omega_0| = {len(Omega)} of {S} scenarios.")
    else:
        Omega = set(range(S))

    def _solve(kappa):
        """One evaluation of the calibration (Section 6): x_kappa (active set) and H^W(kappa)."""
        nonlocal Omega
        x, _, obj, Omega_k, _, g, _, nvars, ncons = WassActiveSetCG(
            problem = problem,
            p = p,
            kappa = kappa,
            Omega = Omega,
            D = D,
            epsilon = epsilon,
            warm = warm,
            max_iter = 100,
            log = log if logger else None,
            samples = train_samples,
            probs = probs
        )
        # Warm start across kappa: the active set of this kappa is the initial one of the next
        Omega = Omega | Omega_k
        H = _compute_H(
            problem = problem,
            x = x,
            p = p,
            epsilon = epsilon,
            D = D,
            samples = train_samples
        )
        return x, obj, g, nvars, ncons, H

    # Solve for lower bound
    x_kappa_l, obj_l, g_l, nvars_l, ncons_l, H_l = _solve(kappa_l)

    # Solve for upper bound
    if kappa_u is None:
        kappa_u = 1.0
        x_kappa_u, obj_u, g_u, nvars_u, ncons_u, H_u = _solve(kappa_u)
        while H_u <= 0:
            if logger:
                log.info("")
            kappa_u = 2 * kappa_u
            x_kappa_u, obj_u, g_u, nvars_u, ncons_u, H_u = _solve(kappa_u)
    else:
        x_kappa_u, obj_u, g_u, nvars_u, ncons_u, H_u = _solve(kappa_u)

        # The given kappa_u is not guaranteed to be unsafe. E.g. in the bootstrap loop, re-solving at the
        # previous kappa* with the CVaR constraints of the new samples gives a more conservative design
        # that may already satisfy every sample in S_in, so H_rob(kappa*) <= 0. In that case kappa_u is
        # a safe endpoint: move the bracket up and expand it until H(kappa_u) > 0.
        step = max(abs(kappa_u - kappa_l), 1e-3)
        n_expand = 0
        while H_l <= 0 and H_u <= 0 and n_expand < max_iter:
            n_expand += 1
            kappa_l = kappa_u
            x_kappa_l, H_l, obj_l, g_l, nvars_l, ncons_l = (
                x_kappa_u, H_u, obj_u, g_u, nvars_u, ncons_u
            )
            kappa_u = kappa_l + step
            step *= 2
            if logger:
                log.info(f"H(kappa_u) <= 0: kappa_l <- {kappa_l}, trying kappa_u = {kappa_u}.")
            x_kappa_u, obj_u, g_u, nvars_u, ncons_u, H_u = _solve(kappa_u)


    if logger:
        log.info("Initial bracket:")
        log.info(f"    kappa_l={kappa_l:.7f}, H(kappa_l)={H_l:.7f}")
        log.info(f"    kappa_u={kappa_u:.7f}, H(kappa_u)={H_u:.7f}")

    # H(kappa_l) <= eps_h instead of H(kappa_l) <= 0: when kappa* = 0, H(0) = +8.9e-16 is round-off
    if H_l > eps_h or H_u <= 0:
        raise ValueError(f"Bounds must satisfy H(kappa_l) <= eps_h and H(kappa_u) > 0. H_l = {H_l}, H_u = {H_u}")
        
    # Update safe incumbent
    x_safe, kappa_safe, H_safe = x_kappa_l, kappa_l, H_l
    cvar_safe, g_safe, obj_safe = kappa_l, g_l, obj_l
    nvars_safe, ncons_safe = nvars_l, ncons_l  # defined even if no trial is ever safe

    if abs(H_l) <= eps_h:
        cc_prob = np.mean(g_l <= 0)
        rep = problem.report(x_kappa_l, H_l, kappa_l, obj_l)
        rep.update({
            "CVaR": kappa_l, "slope": float('nan'),
            "iters": 0, "nvars": nvars_l, "ncons": ncons_l,
            "CC_prob": cc_prob, "H": H_l, "kappa": kappa_l
        })
        return rep

    n = 0
    slope = float('nan')  # defined even if the first iteration falls back to bisection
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

        x_kappa_trial, obj_trial, g_trial, nvars_trial, ncons_trial, H_trial = _solve(kappa_trial)

        if logger:
            log.info("-"*50)
            log.info(f"Iter {n}: w_n: {kappa_u - kappa_l}, theta: {slope:.6f}")
            log.info(f"         kappa_l={kappa_l}, H(kappa_l)={H_l}")
            log.info(f"         kappa_u={kappa_u}, H(kappa_u)={H_u}")
            log.info(f"         kappa_t={kappa_trial}, H(kappa_t)={H_trial}")


        if H_trial <= 0:
            kappa_l, H_l = kappa_trial, H_trial
            x_safe, kappa_safe, H_safe = x_kappa_trial, kappa_trial, H_trial
            obj_safe = obj_trial
            nvars_safe, ncons_safe = nvars_trial, ncons_trial
            cvar_safe, g_safe = kappa_trial, g_trial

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
            kappa_u, H_u = kappa_trial, H_trial

        if kappa_u - kappa_l >= w_old:
            if logger:
                log.info(f"Iter {n}: No progress in bracket width. Apply bisection.")
            kappa_trial = 0.5 * (kappa_l + kappa_u)

            # Solve Master
            x_kappa_trial, obj_trial, g_trial, nvars_trial, ncons_trial, H_trial = _solve(kappa_trial)
            if logger:
                log.info(f"Iter {n}: w_n: {kappa_u - kappa_l}, w_old: {w_old:.6f}")
                log.info(f"         kappa_l={kappa_l}, H(kappa_l)={H_l}")
                log.info(f"         kappa_u={kappa_u}, H(kappa_u)={H_u}")
                log.info(f"         kappa_t={kappa_trial}, H(kappa_t)={H_trial}")

            if H_trial <= 0:
                kappa_l, H_l = kappa_trial, H_trial
                x_safe, kappa_safe, H_safe = x_kappa_trial, kappa_trial, H_trial
                obj_safe = obj_trial
                nvars_safe, ncons_safe = nvars_trial, ncons_trial
                cvar_safe, g_safe = kappa_trial, g_trial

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
                kappa_u, H_u = kappa_trial, H_trial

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


def WassOptimalEpsilon(
        problem: BaseProblem,
        p: float,
        wasseps_L: float = 0.0,
        wasseps_U: float = 1.0,
        norm: float = 2, # NORM FOR WASSERSTEIN DISTANCE
        eps_h: float = 1e-6,
        eps_k: float = 1e-6,
        eps_eps: float = 1e-6, # Tolerance for epsilon bracket
        kappa_l: float = 0.0,
        kappa_u: float | None = None,
        unit_slope: bool = True,
        AS: bool = False, # TODO: TODAVIA NO IMPLEMENTADO
        theta_min: float = 1e-3,
        max_iter: int = 50,
        warm: Any = None,
        logger: bool = True,
        B_max: int = 1000,
        probabilities = None # In case the probabilities are not uniform
    ):
    """
    This function is used to find the optimal epsilon for the Wasserstein DRO
    problem. 

    We consider a epsilon as optimal by checking the value of the quantile in the 
    bootstrap samples, we impose that this quantile has to be negative but close to zero.

    Suppose B bootstrap samples,
    H_B = max(H_b(kappa)) for b in B, we want to find the epsilon such that H_B is negative but close to zero.

    We use a bisection method to find the optimal epsilon, we start with a lower and upper bound for epsilon, 
    and we check the value of H_B for the midpoint of the bounds. If H_B is negative but close to zero, 
    we return the midpoint as the optimal epsilon. 
    If H_B is positive, we update the lower bound to be the midpoint, 
    if H_B is negative but not close to zero, we update the upper bound to be the midpoint.
    """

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

    WassDRO_CVaRCC_kwargs = {
        "problem": problem,
        "p": p,
        "eps_h": eps_h,
        "eps_k": eps_k,
        "kappa_l": kappa_l,
        "kappa_u": kappa_u,
        "unit_slope": unit_slope,
        "AS": AS,
        "theta_min": theta_min,
        "max_iter": max_iter,
        "warm": warm,
        "logger": logger,
        "boost_samples": all_idx_bootstrap_sample,
        "boost_probs": all_idx_bootstrap_probs
    }

    while wasseps_U - wasseps_L > eps_eps:
        wasseps_mid = 0.5 * (wasseps_L + wasseps_U)
        WassDRO_CVaRCC_kwargs["epsilon"] = wasseps_mid
        rep = WassDRO_CVaRCC(**WassDRO_CVaRCC_kwargs)

        x_kappa = {"x1": rep["x1"], "x2": rep["x2"]}
        H_bs, _ = _weighted_var_cvar_all(
            np.asarray(problem.eval_g(x_kappa)),
            np.asarray(all_idx_bootstrap_probs),
            p
        )
        H_B = H_bs.max()

        print(f"Current epsilon: {wasseps_mid}, H_B: {H_B}, wasseps_L: {wasseps_L}, wasseps_U: {wasseps_U}", file=sys.stderr)
        if H_B > 0:
            wasseps_L = wasseps_mid
        elif H_B < -eps_h:
            wasseps_U = wasseps_mid
        else:
            return {
                "optimal_epsilon": wasseps_mid,
                "H_B": H_B,
                "rep": rep
            }


def CV_WassEpsilon(
        problem: BaseProblem,
        p: float,
        epsilons: list[float] | np.ndarray,
        K: int = 5, # Number of replications for cross-validation with 2-folds
        N_train: int = 100, # Number of training scenarios
        N_test: int = 100, # Number of validation scenarios
        cv_quantile: float = 0.90, # Quantile for cross-validation results
        seed: int = 0, # Seed to generate the N_train + N_test scenarios

        norm: float = 2, # NORM FOR WASSERSTEIN DISTANCE
        eps_h: float = 1e-6,
        eps_k: float = 1e-6,
        eps_eps: float = 1e-6, # Tolerance for epsilon bracket
        kappa_l: float = 0.0,
        kappa_u: float | None = None,
        unit_slope: bool = True,
        AS: bool = False, # TODO: TODAVIA NO IMPLEMENTADO
        theta_min: float = 1e-3,
        max_iter: int = 50,
        warm: Any = None,
        logger: bool = True,
        B_max: int = 1000,
        probabilities = None # In case the probabilities are not uniform
    ):

    problem.sample_random(seed=seed, ne=N_train + N_test)


    oos_array = np.zeros((len(epsilons), K))

    all_results = {}
    # Iteraciones del cross-validation con 2-folds
    for k in range(K):
        # Split the samples into training and validation sets
        train_samples = np.random.RandomState(k).choice(N_train + N_test, size=N_train, replace=False)
        test_samples = np.setdiff1d(np.arange(N_train + N_test), train_samples)

        for idx_eps, epsilon in enumerate(epsilons):

            # Update args in WassDRO_CVaRCC
            WassDRO_CVaRCC_kwargs = {
                "problem": problem,
                "p": p,
                "eps_h": eps_h,
                "eps_k": eps_k,
                "kappa_l": kappa_l,
                "kappa_u": kappa_u,
                "unit_slope": unit_slope,
                "AS": AS,
                "theta_min": theta_min,
                "max_iter": max_iter,
                "warm": warm,
                "logger": logger,
                "norm": norm,
                "boost_samples": None,
                "boost_probs": None
            }
            # Run WassDRO_CVaRCC with the current epsilon and train sample
            res_wass_eps = WassDRO_CVaRCC(**WassDRO_CVaRCC_kwargs, epsilon=epsilon, train_samples=train_samples)
            x_opt_wass_eps = {"x1": res_wass_eps["x1"], "x2": res_wass_eps["x2"]}

            all_results[(epsilon, k)] = res_wass_eps
            # Evaluate the oos performance of the solution on the test sample
            oos_array[idx_eps, k] = np.mean(problem.eval_g(x_opt_wass_eps, test_samples) <= 0) # Compute the empirical chance-constraint satisfaction probability on the test set


    # Paper (Ji & Lejeune 2021, Sec. 6.3): cv_quantile-percentile of the VIOLATION <= 1-p.
    # oos_array stores SATISFACTION (1 - violation), so this is the (1-cv_quantile)-quantile >= p.
    quantiles = np.quantile(oos_array, 1 - cv_quantile, axis=1) # shape (len(epsilons),)

    # Smallest epsilon whose quantile oos satisfies the chance constraint
    quant_lt_p = np.where(quantiles >= p)[0]
    if len(quant_lt_p) == 0:
        raise ValueError("No epsilon found that satisfies the chance constraint in cross-validation.")
    idx_optimal_eps = np.argmin(np.asarray(epsilons)[quant_lt_p])

    optimal_epsilon = epsilons[quant_lt_p[idx_optimal_eps]]

    # Run WassDRO_CVaRCC with the optimal epsilon and all samples to get the final solution
    WassDRO_CVaRCC_kwargs = {
        "problem": problem,
        "p": p,
        "eps_h": eps_h,
        "eps_k": eps_k,
        "kappa_l": kappa_l,
        "kappa_u": kappa_u,
        "unit_slope": unit_slope,
        "AS": AS,
        "theta_min": theta_min,
        "max_iter": max_iter,
        "warm": warm,
        "logger": logger,
        "norm": norm,
        "boost_samples": None,
        "boost_probs": None
    }
    optimal_results =WassDRO_CVaRCC(**WassDRO_CVaRCC_kwargs, epsilon=optimal_epsilon, train_samples=None)

    return {
        "opt_epsilon": optimal_epsilon, 
        "optimal_results": optimal_results,
        "optimal_quantile": quantiles[quant_lt_p[idx_optimal_eps]], 
        "quantiles": quantiles,
        "oos_array": oos_array, # (len(epsilons), K) test satisfaction probability per run
        "all_results": all_results
        }
    