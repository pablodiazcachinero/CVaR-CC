from __future__ import annotations
import time
import csv
import pathlib
import contextlib
import io
from dataclasses import dataclass
from typing import Dict, Any, List

from problems import BaseProblem, Problem1, Problem2, Problem3, Problem4, Problem5
from methods import UnitSlopeCVaRCC, RegulaFalsiCVaRCC, AS_UnitSlopeCVaRCC, AS_RegulaFalsiCVaRCC, methodology_5_saa

# ==========================
# CSV HEADER
# ==========================
# The COMMON_HEADER tuple defines the column names that will be written
# into the output CSV file for every experiment. Each row in the results
# corresponds to a single run of a given method on a selected problem,
# with a specific seed, probability level (pf0), and number of scenarios (ne).

COMMON_HEADER = (
    "method","problem","seed","pf0","ne",
    "fobj","x1","x2","VaR","CVaR","slope","iters","time_s",
    "call_secant","nvars","ncons","CC_prob","H"
)

@dataclass
class ExperimentConfig:
    seeds: List[int]
    pf_vals: List[float]
    ne_vals: List[int]
    csv_path: str = "RESULTS_ALLs.csv"
    logger: bool = False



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
    if name in ("5", "prob5"):  
        return Problem5()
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

    def solve_instance(self, method: int, seed: int, pf0: float, ne: int) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self.problem.sample_random(seed, ne)

        if   method == 1: 
            out, self.hist_slope, self.hist = UnitSlopeCVaRCC(self.problem, pf0, logger=self.cfg.logger)
        elif method == 2: 
            out, self.hist_slope, self.hist = RegulaFalsiCVaRCC(self.problem, pf0, logger=self.cfg.logger)
        elif method == 3: 
            out, self.hist_slope, self.hist = AS_UnitSlopeCVaRCC(self.problem, pf0, logger=self.cfg.logger)
        elif method == 4: 
            out, self.hist_slope, self.hist = AS_RegulaFalsiCVaRCC(self.problem, pf0, logger=self.cfg.logger)
        elif method == 5: 
            out = methodology_5_saa(self.problem, pf0)
        else:
            raise ValueError("Unknown method. Use 1, 2, 3, 4 or 5.")

        out["time_s"] = time.perf_counter() - t0
        return out

    def run(self, method: int):
        csv_path = pathlib.Path(self.cfg.csv_path)
        self._ensure_header(csv_path)
        for pf in self.cfg.pf_vals:
            for sd in self.cfg.seeds:
                for ne in self.cfg.ne_vals:
                    print(f"→ method={method}, problem={self.problem.name}, seed={sd}, pf0={pf}, ne={ne} …", end="", flush=True)
                    with contextlib.redirect_stdout(io.StringIO()):
                        rec = self.solve_instance(method, sd, pf, ne)

                    row = {
                        "method": method,
                        "problem": self.problem.name,
                        "seed": sd, "pf0": pf, "ne": ne,
                        "fobj": rec.get("fobj",""),
                        "x1": rec.get("x1",""),
                        "x2": rec.get("x2",""),
                        "VaR": rec.get("VaR",""),
                        "CVaR": rec.get("CVaR",""),
                        "slope": rec.get("slope",""),
                        "iters": rec.get("iters",""),
                        "time_s": rec.get("time_s",""),
                        "call_secant": rec.get("call_secant",""),
                        "nvars": rec.get("nvars",""),
                        "ncons": rec.get("ncons",""),
                        "CC_prob": rec.get("CC_prob",""),
                        "H": rec.get("H","")
                    }

                    with csv_path.open("a", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=COMMON_HEADER)
                        w.writerow(row)
                    print("ok")
        print(f"\nAccumulated results in: {csv_path.resolve()}\n")