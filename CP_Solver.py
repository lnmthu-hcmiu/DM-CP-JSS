from __future__ import print_function
from collections import defaultdict
from ortools.sat.python import cp_model
import pandas as pd
import os
import numpy as np
import time
import joblib

class CP_Solver:
    def __init__(self, data_file: str, obj: str = "cmax", cutoff: int = 3600):
        self.data_file = data_file
        self.cutoff = cutoff
        self.obj = obj
        self.obj_var = []
        self.jobs_data = []
        self.release = {}
        self.duedate = {}
        self.weight = {}
        self.earliest_start = {}
        self.task_to_job = {}
        self.low_bound={}
        self.up_bound={}
        self.job_ids=[]
        self.task_ids=[]
        self.bound_list = []
        self.load_data()
        self.model = cp_model.CpModel()
        self.all_tasks = {}
        self.list_of_vars = []
        self.feature_dict = {}
        self.bound_mapping = {}
        self.horizon: int
        self.define_variables()
        self.add_constraints()
        self.variable_ordering()
        self.define_obj()
    
    def load_data(self):
        """Loads job data from file."""
        df_jobs = pd.read_csv(self.data_file, sep=',')
        opid_counts = {}
        dict_task = {}
        count=0
        
        for index, row in df_jobs.iterrows():
            task_id = int(row['opid'])                    #opid
            duration = int(row['duration'])             #duration
            release = int(row['release'])               #release
            duedate = int(row['duedate'])               #due date
            weight = int(row['weight'])                 #weight
            earliest_start = int(row['earliest_start']) #earliest start
            low_bound = int(row['low_bound'])           #low bound   
            up_bound = int(row['up_bound'])             #up bound
            job_id=int(row['job_id'])


            self.release[count] = int(release)
            self.duedate[count] = int(duedate)
            self.weight[count] = int(weight)
            self.earliest_start[count] = int(earliest_start)
            self.task_to_job[index] = job_id
            self.low_bound[count]=low_bound
            self.up_bound[count]=up_bound

            dict_task[(job_id, task_id)] = count

            self.jobs_data.append((count,[job_id,task_id], duration))
            count += 1

            self.bound_list.append((count, [job_id,task_id],low_bound,up_bound))
            
        self.job_ids=set(job[1][0] for job in self.jobs_data)
        self.task_ids = set(job[1][1] for job in self.jobs_data)

        self.horizon = sum(duration for _,_, duration in self.jobs_data) if self.jobs_data else 0


    def define_variables(self):
        """Defines CP model variables."""
        count = 0
        for count,[job_id, task_id], duration in self.jobs_data:
            lb=self.low_bound[count]
            ub=self.up_bound[count]
            start_var = self.model.NewIntVar(lb, ub, f'start_{count}')
            end_var = self.model.NewIntVar(0, self.horizon, f'end_{count}')
            interval_var = self.model.NewIntervalVar(start_var, duration, end_var, f'interval_{count}')
            self.all_tasks[count] = (start_var, end_var, interval_var)
            self.list_of_vars.append(start_var)
            self.feature_dict[start_var.Index()] = {}  
            self.feature_dict[start_var.Index()] = {
                "earliest_start": self.earliest_start[count],
                "duration": duration,
                "weight": self.weight[count],
                "duedate": self.duedate[count],
                "release": self.release[count],
            }        

    def add_constraints(self):
        """Adds constraints to the CP model."""
        maxload = 0
        for machine in self.task_ids:
            intervals = []
            matched_varlist = []
            workload = 0
            sum_early_start = 0

            tasks_by_job = {}
            for count, [job_id, task_id], duration in self.jobs_data:
                if task_id == machine:
                    if job_id not in tasks_by_job:
                        tasks_by_job[job_id] = []
                    tasks_by_job[job_id].append((count, task_id, duration))

            for job_id in sorted(tasks_by_job.keys()):
                for count, task_id, duration in tasks_by_job[job_id]:
                    start_var = self.all_tasks[count][0]
                    interval_var = self.all_tasks[count][2]
                    early_start = self.feature_dict[start_var.Index()]["earliest_start"]

                    intervals.append(interval_var)
                    matched_varlist.append(start_var)
                    workload += duration
                    sum_early_start += early_start
            self.model.AddNoOverlap(intervals)

            for var in matched_varlist:
                self.feature_dict[var.Index()]["workload"] = workload
                maxload = max(workload, maxload)
        
        for var in self.feature_dict:
            self.feature_dict[var]["maxload"] = maxload
        
        job_to_tasks = {}
        for count, [job_id, task_id], _ in self.jobs_data:
            if job_id not in job_to_tasks:
                job_to_tasks[job_id] = []
            job_to_tasks[job_id].append((task_id, count))

        for job_id in job_to_tasks:
            sorted_tasks = sorted(job_to_tasks[job_id], key=lambda x: self.earliest_start[x[1]])
            for i in range(len(sorted_tasks) - 1):
                current_count = sorted_tasks[i][1]
                next_count = sorted_tasks[i+1][1]
                self.model.Add(self.all_tasks[next_count][0] >= self.all_tasks[current_count][1])


            if task_id == 0:
                self.model.Add(self.all_tasks[count][0] >= self.release[count])

    
    def define_obj(self):
        """Defines the objective function."""
        if self.obj == "cmax":
            self.obj_var = self.model.NewIntVar(0, self.horizon, 'makespan')
            self.model.AddMaxEquality(self.obj_var, [self.all_tasks[job][1] for job in self.all_tasks])
        elif self.obj == "twt":
            self.obj_var = self.model.NewIntVar(0, 4 * len(self.all_tasks) * self.horizon, 'totalweightedtardiness')
            all_tardiness = {}
            for job in self.all_tasks:
                bound = int(self.weight[job] * max(self.horizon - self.duedate[job], 0))
                tardy = self.model.NewIntVar(0, bound, f'tardy_{job}')
                self.model.Add(tardy >= (self.all_tasks[job][1] - self.duedate[job]))
                all_tardiness[job] = tardy
            self.model.Add(self.obj_var == sum(self.weight[job] * all_tardiness[job] for job in all_tardiness))
        elif self.obj == "tmax":
            self.obj_var = self.model.NewIntVar(0, self.horizon, 'tmax')
            all_tardiness = {}
            for job in self.all_tasks:
                bound = int(max(self.horizon - self.duedate[job], 0))
                tardy = self.model.NewIntVar(0, bound, f'tardy_{job}')
                self.model.Add(tardy >= (self.all_tasks[job][1] - self.duedate[job]))
                all_tardiness[job] = tardy
            self.model.AddMaxEquality(self.obj_var, [all_tardiness[job] for job in all_tardiness])

    def variable_ordering(self):
        """Orders start variables based on ranked intervals file."""
        df_ranked = pd.read_csv(self.data_file, sep=',')
        ordered_vars = []
        for index, row in df_ranked.iterrows():
            job = row['opid']
            if job in self.all_tasks:
                ordered_vars.append(self.all_tasks[job][0])
        self.model.AddDecisionStrategy(ordered_vars, cp_model.CHOOSE_LOWEST_MIN, cp_model.SELECT_MIN_VALUE)

    def solve(self):
        """Solves the CP model and returns detailed metrics."""
        self.model.Minimize(self.obj_var)
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = self.cutoff

        start_time = time.time()
        status = solver.Solve(self.model)
        solve_time = time.time() - start_time

        if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:
            objective_value = solver.Value(self.obj_var)
            num_branches = solver.NumBranches()

            job_task_schedule = []
            for count in self.all_tasks:
                start_time = solver.Value(self.all_tasks[count][0])
                job_id, task_id = self.jobs_data[count][1]
                job_task_schedule.append((job_id, task_id, start_time))

            job_task_schedule.sort()

            # Save to file
            lines = [f"Objective value ({self.obj}): {objective_value}",
                    f"Number of branches: {num_branches}",
                    f"Solve time: {solve_time:.4f} seconds",
                    "Detailed solution:"]
            lines += [f"Job {job_id}, Task {task_id}: start at {start_time}" for job_id, task_id, start_time in job_task_schedule]

            output_path = self.data_file.replace("ranked_output", "solved_output").replace(".txt", "_solution.txt")
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, "w") as f:
                f.write("\n".join(lines))

            print(f"Saved solution to {output_path}")
            return objective_value, num_branches, solve_time

        else:
            return None, None, None



if __name__ == "__main__":
    import argparse
    import os
    import numpy as np

    all_obj_values = []
    all_num_branches = []
    all_solve_times = []

    parser = argparse.ArgumentParser()
    parser.add_argument("--base_seed", type=int, default=..., help="Base seed value")
    args = parser.parse_args()

    base_folder = "..."

    for split in range(1):
        for seed_idx in range(100):
            seed = args.base_seed + 10 * seed_idx
            file_path = os.path.join(base_folder, f"split_{split}", "predicted_outputs_by_seed",
                                     f"ranked_output_seed{seed}_split{split}.txt")
            if os.path.exists(file_path):
                print(f"Solving: {file_path}")
                solver = CP_Solver(file_path, obj="cmax")
                obj_val, num_branches, solve_time = solver.solve()
                
                if obj_val is not None:
                    print(f"Solution found: Objective={obj_val}, Branches={num_branches}, Time={solve_time:.4f}s")
                    all_obj_values.append(obj_val)
                    all_num_branches.append(num_branches)
                    all_solve_times.append(solve_time)
                else:
                    print("No feasible solution found for", file_path)
            else:
                print("Missing file:", file_path)

    if all_obj_values:
        print("\n=== Summary Across All Runs ===")
        print(f"Mean Objective Value: {np.mean(all_obj_values):.2f}")
        print(f"Mean Number of Branches: {np.mean(all_num_branches):.2f}")
        print(f"Mean Solve Time (s): {np.mean(all_solve_times):.4f}")
    else:
        print("No feasible solutions found in any run.")
