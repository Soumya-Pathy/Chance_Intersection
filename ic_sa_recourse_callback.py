import argparse
import csv
import glob
import os
import time

import gurobipy as gb
import numpy as np


class expando(object):
    pass


class Farkas_Separation_Subproblem:
    def __init__(self, MP):
        self.data = expando()
        self.variables = expando()
        self.constraints = expando()
        self.results = expando()
        self.MP = MP
        self._build_model()

    def optimize(self, x_value, scenario):
        self.data.scenario = scenario
        obj = 0
        obj += gb.quicksum(self.MP.data.demand[j, scenario] * self.variables.lambda_j[j]
                           for j in range(self.MP.data.J))
        obj += -gb.quicksum(x_value[i] * self.variables.mu_i[i]
                            for i in range(self.MP.data.I))
        self.model.setObjective(obj, gb.GRB.MAXIMIZE)
        self.model.optimize()

        if self.model.status == gb.GRB.OPTIMAL:
            self.results.obj_val = self.model.ObjVal
            self.results.mu_i = np.zeros(self.MP.data.I)
            self.results.lambda_j = np.zeros(self.MP.data.J)
            for i in range(self.MP.data.I):
                self.results.mu_i[i] = self.variables.mu_i[i].X
            for j in range(self.MP.data.J):
                self.results.lambda_j[j] = self.variables.lambda_j[j].X
            self.results.rhs = sum(self.results.lambda_j[j] * self.MP.data.demand[j, scenario]
                                   for j in range(self.MP.data.J))
        else:
            self.results.obj_val = 0

    def _build_model(self):
        self.model = gb.Model()
        self.model.Params.OutputFlag = 0
        self._build_variables()
        self._build_objective()
        self._build_constraints()
        self.model.update()

    def _build_variables(self):
        m = self.model
        self.variables.mu_i = m.addVars([(i) for i in range(self.MP.data.I)],
                                        lb=0, vtype=gb.GRB.CONTINUOUS, name="mu_i")
        self.variables.lambda_j = m.addVars([(j) for j in range(self.MP.data.J)],
                                            lb=0, vtype=gb.GRB.CONTINUOUS, name="lambda_j")
        m.update()

    def _build_objective(self):
        self.model.setObjective(0, gb.GRB.MAXIMIZE)

    def _build_constraints(self):
        m = self.model
        self.constraints.c1 = m.addConstrs(
            (self.variables.mu_i[i] >= self.MP.data.d_ij[i, j] * self.variables.lambda_j[j]
             for i in range(self.MP.data.I) for j in range(self.MP.data.J)), "dual_feasibility"
        )
        self.constraints.c2 = m.addConstr(
            gb.quicksum(self.variables.mu_i[i] for i in range(self.MP.data.I))
            + gb.quicksum(self.variables.lambda_j[j] for j in range(self.MP.data.J)) <= 1,
            "normalization"
        )


class Lovasz_Max_Separation:
    def __init__(self, MP):
        self.data = expando()
        self.results = expando()
        self.MP = MP

    def optimize(self, h_value, z_value):
        order = np.argsort(-z_value, kind="mergesort")
        pi = np.zeros(self.MP.data.O)
        current_value = 0.0

        for o in order:
            next_value = max(current_value, h_value[o])
            pi[o] = next_value - current_value
            current_value = next_value

        self.results.pi_o = pi
        self.results.obj_val = float(np.dot(pi, z_value))
        return self.results.obj_val


class IC_SA_Separation:
    def __init__(self, MP):
        self.MP = MP
        self.data = expando()
        self.results = expando()
        self.farkas_model = Farkas_Separation_Subproblem(MP)
        self.lovasz_model = Lovasz_Max_Separation(MP)

    def separate_feasibility(self, x_value, beta_value, add_lazy):
        cuts_added = 0
        for o in range(self.MP.data.O):
            if beta_value[o] > 0.5:
                continue
            self.farkas_model.optimize(x_value, o)
            if self.farkas_model.results.obj_val > self.MP.params.cut_tol:
                rhs = self.farkas_model.results.rhs
                add_lazy(
                    gb.quicksum(self.farkas_model.results.mu_i[i] * self.MP.variables.x_i[i]
                                for i in range(self.MP.data.I))
                    + rhs * self.MP.variables.beta_o[o] >= rhs
                )
                cuts_added += 1
                break
        return cuts_added

    def separate_ic(self, x_value, beta_value, add_cut):
        best_obj = self.MP.params.cut_tol
        best_mu = None
        best_lambda = None

        for o in range(self.MP.data.O):
            self.farkas_model.optimize(x_value, o)
            if self.farkas_model.results.obj_val > best_obj:
                best_obj = self.farkas_model.results.obj_val
                best_mu = np.copy(self.farkas_model.results.mu_i)
                best_lambda = np.copy(self.farkas_model.results.lambda_j)

        if best_mu is None:
            return 0

        h_value = np.zeros(self.MP.data.O)
        for o in range(self.MP.data.O):
            h_value[o] = sum(best_lambda[j] * self.MP.data.demand[j, o] for j in range(self.MP.data.J))

        z_value = 1.0 - beta_value
        y_value = sum(best_mu[i] * x_value[i] for i in range(self.MP.data.I))
        value = self.lovasz_model.optimize(h_value, z_value)

        if y_value + self.MP.params.cut_tol < value:
            add_cut(
                gb.quicksum(best_mu[i] * self.MP.variables.x_i[i] for i in range(self.MP.data.I))
                >= gb.quicksum(self.lovasz_model.results.pi_o[o] * (1 - self.MP.variables.beta_o[o])
                               for o in range(self.MP.data.O))
            )
            return 1
        return 0


class Relaxed_Master:
    def __init__(self, instance_file, count=0, scenarios=None, output_dir="results",
                 time_limit=None, ep=0.000001, de=0.0001,
                 threads=None, mip_gap=None, seed=None, log_to_console=0):
        self.data = expando()
        self.variables = expando()
        self.constraints = expando()
        self.params = expando()
        self.results = expando()
        self.params.instance_file = instance_file
        self.params.i = count
        self.params.scenarios = scenarios
        self.params.output_dir = output_dir
        self.params.time_limit = time_limit
        self.params.threads = threads
        self.params.mip_gap = mip_gap
        self.params.seed = seed
        self.params.log_to_console = log_to_console
        self._load_data()
        self._build_model()
        self._init_benders_params(ep=ep, de=de)
        self._start_from_previous()

    def optimize(self):
        if not os.path.exists(self.params.output_dir):
            os.makedirs(self.params.output_dir)

        start1 = time.time()
        self.ic_separator = IC_SA_Separation(self)
        self.data.preprocessing_time = time.time() - start1

        self.model.Params.LazyConstraints = 1
        self.model.Params.PreCrush = 1
        self.model.Params.LogToConsole = self.params.log_to_console
        if self.params.time_limit is not None:
            self.model.Params.TimeLimit = self.params.time_limit
        if self.params.threads is not None:
            self.model.Params.Threads = self.params.threads
        if self.params.mip_gap is not None:
            self.model.Params.MIPGap = self.params.mip_gap
        if self.params.seed is not None:
            self.model.Params.Seed = self.params.seed

        self.model._MP = self
        self.model._vars = self.model.getVars()
        self.model.Params.LogFile = os.path.join(
            self.params.output_dir, "IC-SA-R-" + str(self.params.i + 1) + ".log"
        )

        self._write_log("Time spent to pre-process the code: " + str(self.data.preprocessing_time))
        start = time.time()
        self.model.optimize(callbackfunc)
        self.results.runtime = time.time() - start
        self._collect_results()
        self._write_log("Time taken by the code for the instance "
                        + str(self.params.i + 1) + "= " + str(self.results.runtime))
        self._write_log("Number of scenarios: " + str(self.data.O))
        self._write_log("Cut tolerance: " + str(self.params.cut_tol))
        self._write_log("Bound tolerance: " + str(self.params.bound_tol))
        self._write_log("Time limit: " + str(self.params.time_limit))
        self._write_log("Threads: " + str(self.params.threads))
        self._write_log("MIPGap parameter: " + str(self.params.mip_gap))
        self._write_log("Seed: " + str(self.params.seed))
        self._write_log("Number of IC-SA cuts: " + str(self.data.ic_cuts))
        self._write_log("Number of feasibility cuts: " + str(self.data.lazy_cuts))
        self._write_log("Number of callback calls: " + str(self.data.callback_calls))
        self._write_log("Upper Bound: " + str(self.data.ub))
        self._write_log("Lower Bound: " + str(self.data.lb))
        self._write_log("MIP Gap: " + str(self.results.mip_gap))

    def _load_data(self):
        raw = np.load(self.params.instance_file, allow_pickle=True)
        self.data.c_i = np.asarray(raw["c"], dtype=float)
        self.data.d_ij = np.asarray(raw["d"], dtype=float)
        self.data.demand = np.asarray(raw["demand"], dtype=float)
        self.data.epsilon = float(raw["epsilon"])
        self.data.I = self.data.c_i.shape[0]
        self.data.J = self.data.demand.shape[0]
        if self.params.scenarios is not None:
            self.data.demand = self.data.demand[:, :self.params.scenarios]
        self.data.O = self.data.demand.shape[1]
        if "p" in raw:
            self.data.p_o = np.asarray(raw["p"], dtype=float)[:self.data.O]
            self.data.p_o = self.data.p_o / np.sum(self.data.p_o)
        else:
            self.data.p_o = np.ones(self.data.O) / self.data.O

    def _build_model(self):
        self.model = gb.Model()
        self._build_variables()
        self._build_objective()
        self._build_constraints()
        self.model.update()

    def _build_variables(self):
        m = self.model
        self.variables.x_i = m.addVars([(i) for i in range(self.data.I)],
                                       lb=0, vtype=gb.GRB.CONTINUOUS, name="x_i")
        self.variables.beta_o = m.addVars([(o) for o in range(self.data.O)],
                                          vtype=gb.GRB.BINARY, name="beta_o")
        m.update()

    def _build_objective(self):
        obj = gb.quicksum(self.data.c_i[i] * self.variables.x_i[i] for i in range(self.data.I))
        self.model.setObjective(obj, gb.GRB.MINIMIZE)

    def _build_constraints(self):
        m = self.model
        self.constraints.c1 = m.addConstr(
            gb.quicksum(self.data.p_o[o] * self.variables.beta_o[o] for o in range(self.data.O))
            <= self.data.epsilon, "chance_budget"
        )

    def _init_benders_params(self, ep=0.000001, de=0.0001):
        self.params.cut_tol = ep
        self.params.bound_tol = de
        self.data.upper_bounds = []
        self.data.lower_bounds = []
        self.data.ub = gb.GRB.INFINITY
        self.data.lb = -gb.GRB.INFINITY
        self.data.ic_cuts = 0
        self.data.lazy_cuts = 0
        self.data.callback_calls = 0
        self.data.extra = 0.0

    def _start_from_previous(self):
        pass

    def _collect_results(self):
        self.results.status = self.model.Status
        self.results.obj_val = self.model.ObjVal if self.model.SolCount > 0 else None
        self.results.best_bound = self.model.ObjBound
        self.results.mip_gap = self.model.MIPGap if self.model.SolCount > 0 else None
        self.data.lb = self.results.best_bound
        if self.results.obj_val is not None:
            self.data.ub = self.results.obj_val

    def _write_log(self, text):
        log_file = os.path.join(self.params.output_dir,
                                "output_IC-SA-R-" + str(self.params.i + 1) + ".txt")
        print(text, file=open(log_file, "a"))

    def write_summary_row(self, csv_file):
        header = ["instance", "file", "scenarios", "method", "status", "objective", "bound",
                  "gap", "runtime", "ic_cuts", "lazy_cuts", "callback_calls",
                  "cut_tol", "bound_tol", "time_limit", "threads", "mip_gap_param", "seed"]
        write_header = not os.path.exists(csv_file)
        with open(csv_file, "a", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(header)
            writer.writerow([self.params.i + 1, self.params.instance_file, self.data.O, "IC-SA-R",
                             self.results.status, self.results.obj_val, self.results.best_bound,
                             self.results.mip_gap, self.results.runtime, self.data.ic_cuts,
                             self.data.lazy_cuts, self.data.callback_calls, self.params.cut_tol,
                             self.params.bound_tol, self.params.time_limit, self.params.threads,
                             self.params.mip_gap, self.params.seed])


def callbackfunc(model, where):
    MP = model._MP

    if where == gb.GRB.Callback.MIPSOL:
        MP.data.callback_calls += 1
        x_value = np.zeros(MP.data.I)
        beta_value = np.zeros(MP.data.O)
        for i in range(MP.data.I):
            x_value[i] = model.cbGetSolution(MP.variables.x_i[i])
        for o in range(MP.data.O):
            beta_value[o] = model.cbGetSolution(MP.variables.beta_o[o])
        cuts = MP.ic_separator.separate_feasibility(x_value, beta_value, model.cbLazy)
        MP.data.lazy_cuts += cuts

    if where == gb.GRB.Callback.MIPNODE:
        if model.cbGet(gb.GRB.Callback.MIPNODE_STATUS) != gb.GRB.OPTIMAL:
            return
        MP.data.callback_calls += 1
        x_value = np.zeros(MP.data.I)
        beta_value = np.zeros(MP.data.O)
        for i in range(MP.data.I):
            x_value[i] = model.cbGetNodeRel(MP.variables.x_i[i])
        for o in range(MP.data.O):
            beta_value[o] = model.cbGetNodeRel(MP.variables.beta_o[o])
        cuts = MP.ic_separator.separate_ic(x_value, beta_value, model.cbCut)
        MP.data.ic_cuts += cuts


def collect_instance_files(input_path):
    if os.path.isdir(input_path):
        return sorted(glob.glob(os.path.join(input_path, "*.npz")))
    return [input_path]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path")
    parser.add_argument("--scenarios", type=int, default=None)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--time-limit", type=float, default=None)
    parser.add_argument("--cut-tol", type=float, default=0.000001)
    parser.add_argument("--bound-tol", type=float, default=0.0001)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--mip-gap", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--log-to-console", type=int, default=0)
    args = parser.parse_args()

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
    csv_file = os.path.join(args.output_dir, "summary_IC-SA-R.csv")

    for i, instance_file in enumerate(collect_instance_files(args.input_path)):
        m = Relaxed_Master(instance_file, count=i, scenarios=args.scenarios, output_dir=args.output_dir,
                           time_limit=args.time_limit, ep=args.cut_tol,
                           de=args.bound_tol, threads=args.threads,
                           mip_gap=args.mip_gap, seed=args.seed,
                           log_to_console=args.log_to_console)
        m.optimize()
        m.write_summary_row(csv_file)


if __name__ == "__main__":
    main()
