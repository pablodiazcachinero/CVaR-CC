from __future__ import annotations

import contextlib
import csv
import io
import pathlib
import time
from dataclasses import dataclass
from typing import Any

from methods_dro import CVaRCC, methodology_5_saa, DRO_CVaRCC, DRO_CVaRCC2, DRO_CVaRCC3, WassDRO_CVaRCC
from methods_dro_b2 import DRO_CVaRCC_B2
from problems import BaseProblem, Problem1, Problem2, Problem3, Problem4

# ==========================
# CSV HEADER
# ==========================
# The COMMON_HEADER tuple defines the column names that will be written
# into the output CSV file for every experiment. Each row in the results
# corresponds to a single run of a given method on a selected problem,
# with a specific seed, probability level (p), and number of scenarios (ne).

COMMON_HEADER = (
    "method","problem","seed","p","ne",
    "fobj","x1","x2","H","CVaR","slope","iters","time_s",
    "nvars","ncons","CC_prob","kappa","VaR","Status","MIPGap","ObjBound"
)

@dataclass
class ExperimentConfig:
    seeds: list[int]
    p_vals: list[float]
    ne_vals: list[int]
    csv_path: str = "RESULTS_ALLs.csv"
    logger: bool = False
    # Tuning parameters for the CVaRCC method
    kappa_l: float = 0.0
    kappa_u: float = 1.0
    eps_h: float = 1e-6
    eps_k: float = 1e-6
    theta_min: float = 1e-3
    max_iter: int = 100
    B_max: int = 1000
    # For Wasserstein DRO method
    epsilon: float = 0.0
    norm: float = 2.0



# =======================================================================================
# Problem Factory: This function acts as a simple factory for creating problem instances.
# =======================================================================================

def make_problem(name: str) -> BaseProblem:
    name = name.lower()
    if name in ("1", "prob1"):  
        return Problem1()
    if name in ("2", "prob2"):  
        return Problem2()
    if name in ("3", "prob3"):  
        return Problem3()
    if name in ("4", "prob4"):  
        return Problem4()
    raise ValueError(f"Unknown problem: {name}")

# ===========================================================================================================
# ExperimentRunner: This class manages the execution of experiments for a given problem and configuration. 
# ===========================================================================================================

class ExperimentRunner:
    def __init__(self, problem: BaseProblem, cfg: ExperimentConfig):
        self.problem = problem
        self.cfg = cfg

    def _ensure_header(self, path: pathlib.Path):
        if not path.exists():
            with path.open("w", newline="") as f:
                csv.writer(f).writerow(COMMON_HEADER)

    def solve_instance(self, method: int, seed: int, p: float, ne: int) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.problem.sample_random(seed, ne)

        if   method == 1: 
            out = CVaRCC(
                problem=self.problem,
                p=p,
                eps_h=self.cfg.eps_h,
                eps_k=self.cfg.eps_k,
                kappa_l=self.cfg.kappa_l,
                kappa_u=self.cfg.kappa_u,
                unit_slope=False,
                AS=False,
                max_iter=self.cfg.max_iter,
                logger=self.cfg.logger
            )
        elif method == 2: 
            out = CVaRCC(
                problem=self.problem,
                p=p,
                eps_h=self.cfg.eps_h,
                eps_k=self.cfg.eps_k,
                kappa_l=self.cfg.kappa_l,
                kappa_u=self.cfg.kappa_u,
                unit_slope=True,
                AS=False,
                theta_min=self.cfg.theta_min,
                max_iter=self.cfg.max_iter,
                logger=self.cfg.logger
            )
        elif method == 3: 
            out = CVaRCC(
                problem=self.problem,
                p=p,
                eps_h=self.cfg.eps_h,
                eps_k=self.cfg.eps_k,
                kappa_l=self.cfg.kappa_l,
                kappa_u=self.cfg.kappa_u,
                unit_slope=False,
                AS=True,
                max_iter=self.cfg.max_iter,
                logger=self.cfg.logger
            )
        elif method == 4: 
            out = CVaRCC(
                problem=self.problem,
                p=p,
                eps_h=self.cfg.eps_h,
                eps_k=self.cfg.eps_k,
                kappa_l=self.cfg.kappa_l,
                kappa_u=self.cfg.kappa_u,
                unit_slope=True,
                AS=True,
                theta_min=self.cfg.theta_min,
                max_iter=self.cfg.max_iter,
                logger=self.cfg.logger
            )
        elif method == 5: 
            out = methodology_5_saa(self.problem, p)
        elif method == 6:
            out = DRO_CVaRCC(
                problem=self.problem,
                p=p,
                eps_h=self.cfg.eps_h,
                eps_k=self.cfg.eps_k,
                kappa_l=self.cfg.kappa_l,
                kappa_u=self.cfg.kappa_u,
                unit_slope=True,
                AS=True,
                theta_min=self.cfg.theta_min,
                max_iter=self.cfg.max_iter,
                logger=self.cfg.logger,
                B_max = self.cfg.B_max,
                C_max = 10
            )
        elif method == 7:
            out = DRO_CVaRCC_B2(
                problem=self.problem,
                p=p,
                eps_h=self.cfg.eps_h,
                eps_k=self.cfg.eps_k,
                kappa_l=self.cfg.kappa_l,
                kappa_u=self.cfg.kappa_u,
                unit_slope=True,
                AS=True,
                theta_min=self.cfg.theta_min,
                max_iter=self.cfg.max_iter,
                logger=self.cfg.logger,
                B_max = self.cfg.B_max,
                C_max = 10
            )
        elif method == 8:
            out = DRO_CVaRCC3(
                problem=self.problem,
                p=p,
                eps_h=self.cfg.eps_h,
                eps_k=self.cfg.eps_k,
                kappa_l=self.cfg.kappa_l,
                kappa_u=self.cfg.kappa_u,
                unit_slope=True,
                AS=True,
                theta_min=self.cfg.theta_min,
                max_iter=self.cfg.max_iter,
                logger=self.cfg.logger,
                B_max = self.cfg.B_max,
                C_max = 10
            )
        elif method == 9:
            out = WassDRO_CVaRCC(
                problem=self.problem,
                p=p,
                eps_h=self.cfg.eps_h,
                eps_k=self.cfg.eps_k,
                kappa_l=self.cfg.kappa_l,
                kappa_u=self.cfg.kappa_u,
                unit_slope=True,
                AS=False,
                theta_min=self.cfg.theta_min,
                max_iter=self.cfg.max_iter,
                logger=self.cfg.logger,
                epsilon=self.cfg.epsilon,
                norm=self.cfg.norm                
            )
        else:
            raise ValueError("Unknown method. Use 1, 2, 3, 4, 5 or 6.")

        out["time_s"] = time.perf_counter() - t0
        return out

    def run(self, method: int):
        csv_path = pathlib.Path(self.cfg.csv_path)
        self._ensure_header(csv_path)
        for pf in self.cfg.p_vals:
            for sd in self.cfg.seeds:
                for ne in self.cfg.ne_vals:
                    print(f"→ method={method}, problem={self.problem.name}, seed={sd}, p={pf}, ne={ne} …", end="", flush=True)
                    with contextlib.redirect_stdout(io.StringIO()):
                        rec = self.solve_instance(method, sd, pf, ne)

                    row = {
                        "method": method,
                        "problem": self.problem.name,
                        "seed": sd, "p": pf, "ne": ne,
                        "fobj": rec.get("fobj",""),
                        "x1": rec.get("x1",""),
                        "x2": rec.get("x2",""),
                        "H": rec.get("H",""),
                        "CVaR": rec.get("CVaR",""),
                        "slope": rec.get("slope",""),
                        "iters": rec.get("iters",""),
                        "time_s": rec.get("time_s",""),
                        "nvars": rec.get("nvars",""),
                        "ncons": rec.get("ncons",""),
                        "CC_prob": rec.get("CC_prob",""),
                        "kappa": rec.get("kappa",""),
                        "VaR": rec.get("VaR",""),
                        "Status": rec.get("Status", ""),
                        "MIPGap": rec.get("MIPGap", ""),
                        "ObjBound": rec.get("ObjBound", ""),
                    }

                    with csv_path.open("a", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=COMMON_HEADER)
                        w.writerow(row)
                    print("ok")
        print(f"\nAccumulated results in: {csv_path.resolve()}\n")