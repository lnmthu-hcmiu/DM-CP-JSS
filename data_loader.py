from __future__ import print_function
import torch
import os
import utils
import numpy as np
import pandas as pd
import collections
from ortools.sat.python import cp_model
import random
import argparse
import abc
from sklearn.datasets import make_swiss_roll, make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

class JSSGenerator:
    """Generate labeled job shop scheduling instances."""

    def sample_jss(seed, nmachines, njobs, h=1.6, objective="cmax"):
        random.seed(seed)
        """Minimal jobshop problem."""
        N = njobs
        M = nmachines
        jobs_data = []
        release = {}
        duedate = {}
        weight = {}
        totaljobduration = []
        seed_column = []
        for i in range(N):
            nops = M 
            jorder = list(range(M))
            random.shuffle(jorder)
            jorder = jorder[:nops]
            jtime = [random.randint(1,50) for _ in range(nops)]
            totaldur = sum([jtime[j] for j in range(nops)])
            totaltime = np.sum(jtime)
            release[i] = random.randint(0, int(totaltime/2))
            duedate[i] = int(release[i] + h*totaltime)
            weight[i] = random.choices([1, 2, 4], [0.2, 0.6, 0.2])[0]
            totaljobduration.append(totaldur)
            job = [(jorder[j],
                    jtime[j],
                    sum([jtime[k] for k in range(j)]),
                    sum([jtime[k] for k in range(j, nops)])) for j in range(nops)]
            jobs_data.append(job)
            seed_column.extend([seed]*nops)

        machines_count = 1 + max(task[0] for job in jobs_data for task in job)
        all_machines = range(machines_count)
        jobs_count = len(jobs_data)
        all_jobs = range(jobs_count)

        # Compute horizon.
        horizon = sum(task[1] for job in jobs_data for task in job)

        task_type = collections.namedtuple('task_type', 'start end interval')
        assigned_task_type = collections.namedtuple('assigned_task_type', 'start job index')


        optimal_obj = None
        # Create the model.
        model = cp_model.CpModel()
        # Create jobs.
        all_tasks = {}
        list_of_vars = []
        varlist = []
        feature_dict = {}
        count = 0
        for job in all_jobs:
            total_dur = 0
            earliest_start = release[job]
            matched_varlist = []
            for task_id, task in enumerate(jobs_data[job]):
                start_var = model.NewIntVar(0, horizon, 'start_%i_%i' % (job, task_id))
                duration = task[1]
                end_var = model.NewIntVar(0, horizon, 'end_%i_%i' % (job, task_id))
                interval_var = model.NewIntervalVar(start_var, duration, end_var, 'interval_%i_%i' % (job, task_id))
                all_tasks[job, task_id] = task_type(start=start_var, end=end_var, interval=interval_var)
                list_of_vars.append((all_tasks[job, task_id].end, task[0], (job, task_id), count))
                varlist.append(start_var)
                feature_dict[start_var.Index()] = {}  # [task_id, earliest_start, duration, 0, 0,  0]  # task_id, earliest_start, duration, workload, sum_early
                feature_dict[start_var.Index()]["taskid"] = task_id
                feature_dict[start_var.Index()]["earliest_start"] = earliest_start
                feature_dict[start_var.Index()]["duration"] = duration
                feature_dict[start_var.Index()]["weight"] = weight[job]
                feature_dict[start_var.Index()]["duedate"] = duedate[job]
                feature_dict[start_var.Index()]["release"] = release[job]
                earliest_start += duration
                matched_varlist.append(start_var)
                total_dur += duration
                for var in matched_varlist:
                    feature_dict[var.Index()]["total_dur"] = total_dur  
                count += 1

        # Create and add disjunctive constraints.
        maxload = 0
        for machine in all_machines:
            intervals = []
            matched_varlist = []
            workload = 0
            # sum_early_start = 0
            for job in all_jobs:
                for task_id, task in enumerate(jobs_data[job]):
                    if task[0] == machine:
                        intervals.append(all_tasks[job, task_id].interval)
                        matched_varlist.append(all_tasks[job, task_id].start)
                        workload += task[1]
            model.AddNoOverlap(intervals)
            for var in matched_varlist:
                feature_dict[var.Index()]["workload"] = workload
                maxload = max(workload, maxload)
        for var in feature_dict:
            feature_dict[var]["maxload"] = maxload

        # Add precedence contraints.
        for job in all_jobs:
            for task_id in range(0, len(jobs_data[job]) - 1):
                model.Add(all_tasks[job, task_id + 1].start >= all_tasks[job, task_id].end)
                if task_id == 0:
                    model.Add(all_tasks[job, task_id].start >= release[job])

        # define objective function
        if objective == "cmax":
            # Makespan objective.
            obj_var = model.NewIntVar(0, horizon, 'makespan')
            model.AddMaxEquality(obj_var, [all_tasks[(job, len(jobs_data[job]) - 1)].end for job in all_jobs])
        if objective == "twt":
            # total weighted tardiness.
            obj_var = model.NewIntVar(0, 4*len(all_jobs)*horizon, 'totalweightedtardiness')
            all_tardiness = {}
            for job in all_jobs:
                bound = int(weight[job]*max(horizon-duedate[job], 0))
                tardy = model.NewIntVar(0, bound, 'tardy_%i' % (job))
                model.Add(tardy >= (all_tasks[(job, len(jobs_data[job]) - 1)].end - duedate[job])) #instance["weight"][job] *
                all_tardiness[job] = tardy
            model.Add(obj_var == sum(weight[job] * all_tardiness[job] for job in all_jobs))
        if objective == "tmax":
            # Max Tardiness.
            obj_var = model.NewIntVar(0, horizon, 'tmax')
            all_tardiness = {}
            for job in all_jobs:
                bound = int(max(horizon-duedate[job], 0))
                tardy = model.NewIntVar(0, bound, 'tardy_%i' % (job))
                model.Add(tardy >= (all_tasks[(job, len(jobs_data[job]) - 1)].end - duedate[job])) 
                all_tardiness[job] = tardy
            model.AddMaxEquality(obj_var, [all_tardiness[job] for job in all_jobs])

        # Solve model.
        model.Minimize(obj_var)
        solver = cp_model.CpSolver()
        status = solver.Solve(model)
        if status == 3:
            exit()

        if status == cp_model.OPTIMAL:
            disjunctive_raw_features = []
            labels = []
            seeds=[]
            # Print out the optimal objective value.
            optimal_obj = int(solver.ObjectiveValue())

            # compute the maximum ending time for normalization
            max_end = max([solver.Value(var[0]) for var in list_of_vars])

            # construct training data
            max_totaljobduration = max(totaljobduration)
            max_duedate = max([duedate[idx] for idx in duedate])
            max_weight = max([weight[w] for w in weight])

            for var in list_of_vars:
                (job, task_id) = var[2]
                disjunctive_raw_features.append([
                    float(task_id),
                    float(jobs_data[job][task_id][1]),
                    float(jobs_data[job][task_id][2]),
                    float(jobs_data[job][task_id][3]),
                    float(totaljobduration[job]),
                    float(duedate[job]),
                    float(weight[job]),
                    float(release[job]),
                    float(feature_dict[all_tasks[job, task_id].start.Index()]["earliest_start"]),
                    float(feature_dict[all_tasks[job, task_id].start.Index()]["workload"])
                ])
                labels.append(float(solver.Value(all_tasks[job, task_id].start)))
                seeds.append(float(seed_column[job]))

        # Convert to PyTorch tensors
        feature_tensor = torch.tensor(disjunctive_raw_features, dtype=torch.float32)
        labels_tensor = torch.tensor(labels, dtype=torch.float32)
        seeds_tensor = torch.tensor(seeds)
        dataset_tensor = torch.cat((feature_tensor, labels_tensor.unsqueeze(1), seeds_tensor.unsqueeze(1)), dim=1)

        return feature_tensor,labels_tensor,obj_var,seed,dataset_tensor

def split_train_test(data_directory_path, filename, test_size=0.5):
    """Split training and test instances by seed."""
    # Load the dataset with the seed column
    file_path = os.path.join(data_directory_path, filename)
    data = np.loadtxt(file_path, dtype=np.float32)
    
    # The last column is the seed value
    seeds = data[:, -1]
    
    # Get unique seed values
    unique_seeds = np.unique(seeds)
    
    # Shuffle the seeds and split into train and test sets
    np.random.shuffle(unique_seeds)
    
    # Determine how many seeds go into the test set
    num_test_seeds = int(len(unique_seeds) * test_size)
    test_seeds = unique_seeds[:num_test_seeds]
    train_seeds = unique_seeds[num_test_seeds:]
    
    # Select row indices corresponding to the selected seeds for train and test
    train_indices = np.where(np.isin(seeds, train_seeds))[0]
    test_indices = np.where(np.isin(seeds, test_seeds))[0]

    # Save only the indices
    np.savetxt(os.path.join(data_directory_path, "index_train.txt"), train_indices, fmt="%d")
    np.savetxt(os.path.join(data_directory_path, "index_test.txt"), test_indices, fmt="%d")

    print(f"Train and test datasets saved based on seed values.")

def _get_index_train_test_path(data_directory_path, split_num, train=True):
    """
       Method to generate the path containing the training/test split for the given split number (generally from 1 to 20).
       @param split_num      Split number for which the data has to be generated
       @param train          Is true if the data is training data. Else false.
       @return path          Path of the file containing the requried data
       Example: split_num=5 --> index_train_05.txt, index_test_05.txt
    """
    if train:
        return os.path.join(data_directory_path, "index_train_" + str(split_num) + ".txt") 
    else:
        return os.path.join(data_directory_path, "index_test_" + str(split_num) + ".txt")

############################
### JSS regression tasks ###
class JSS_Dataset(object):
    def __init__(self, config, split, validation=False):
        """
        Load JSS regression dataset from the newly structured directory.
        """

        # Define structured dataset directory
        dataset_name = f"JSS_{config.data.obj}_nm{config.data.nmachine}_nj{config.data.njob}_h{config.data.duedate}"
        _DATA_DIRECTORY_PATH = os.path.join(config.data.data_root, "JSS_Datasets", dataset_name)

        # Define new file paths
        _DATA_FILE = os.path.join(_DATA_DIRECTORY_PATH, "data_1.txt")
        _INDEX_FEATURES_FILE = os.path.join(_DATA_DIRECTORY_PATH, "index_features.txt")
        _INDEX_TARGET_FILE = os.path.join(_DATA_DIRECTORY_PATH, "index_target.txt")

        # Set random seed for reproducibility
        utils.set_random_seed(1)

        # Load the data
        self.raw_data_all = np.loadtxt(_DATA_FILE, dtype=np.float32)

        # Load feature and target indices
        index_features = np.loadtxt(_INDEX_FEATURES_FILE, dtype=int)
        index_target = int(np.loadtxt(_INDEX_TARGET_FILE))

        # Extract features (X) and target (y)
        X = self.raw_data_all[:, index_features]
        y = self.raw_data_all[:, index_target]

        # Split dataset into train and test sets
        index_train_path = os.path.join(_DATA_DIRECTORY_PATH, "index_train.txt")
        index_test_path = os.path.join(_DATA_DIRECTORY_PATH, "index_test.txt")
        if os.path.exists(index_train_path):
            train_idx = np.loadtxt(index_train_path, dtype=int)
        else:
            train_idx = None
            print(f"[Info] Skipped loading {index_train_path} (not needed for testing)")
        if os.path.exists(index_test_path):
            test_idx = np.loadtxt(index_test_path, dtype=int)
        else:
            test_idx = None
            print(f"[Info] Skipped loading {index_test_path} (not needed for testing)")

        self.raw_test_data = self.raw_data_all[test_idx]

        x_train, y_train = X[train_idx], y[train_idx].reshape(-1, 1)
        x_test, y_test = X[test_idx], y[test_idx].reshape(-1, 1)




        # Further split train set into train/validation if needed
        if validation:
            split_idx = int(config.diffusion.nonlinear_guidance.train_ratio * len(x_train))
            x_test, y_test = x_train[split_idx:], y_train[split_idx:]
            x_train, y_train = x_train[:split_idx], y_train[:split_idx]

        # Convert to PyTorch Tensors
        self.x_train = torch.tensor(x_train, dtype=torch.float32)
        self.y_train = torch.tensor(y_train, dtype=torch.float32)
        self.x_test = torch.tensor(x_test, dtype=torch.float32)
        self.y_test = torch.tensor(y_test, dtype=torch.float32)

        # Store Dataset Properties
        if hasattr(self, 'x_train') and self.x_train is not None and len(self.x_train.shape) == 2:
            self.train_n_samples, self.train_dim_x = self.x_train.shape
        else:
            self.train_n_samples, self.train_dim_x = 0, 0

        self.train_dim_y = self.y_train.shape[1]
        if hasattr(self, 'x_test') and self.x_test is not None and len(self.x_test.shape) == 2:
            self.test_n_samples, self.test_dim_x = self.x_test.shape
        else:
            self.test_n_samples, self.test_dim_x = 0, 0
        self.test_dim_y = self.y_test.shape[1]

        # Feature Normalization (Standardization)
        self.normalize_x = config.data.normalize_x
        self.normalize_y = config.data.normalize_y
        self.scaler_x, self.scaler_y = None, None

        if self.normalize_x:
            self.normalize_train_test_x()
        if self.normalize_y:
            self.normalize_train_test_y()
        self.train_dataset = self.return_dataset(split="train")

    # Normalize Features 
    def normalize_train_test_x(self):
        self.scaler_x = StandardScaler(with_mean=True, with_std=True)
        if self.x_train is not None and len(self.x_train.shape) == 3:
            x_train_flat = self.x_train.reshape(-1, self.x_train.shape[-1])
            x_train_scaled = self.scaler_x.fit_transform(x_train_flat).astype(np.float32)
            self.x_train = torch.from_numpy(x_train_scaled).reshape(self.x_train.shape)
        elif self.x_train is not None:
            self.x_train = torch.from_numpy(
                self.scaler_x.fit_transform(self.x_train).astype(np.float32))
        if self.x_test is not None and len(self.x_test.shape) == 3:
            x_train_flat = self.x_test.reshape(-1, self.x_test.shape[-1])
            x_train_scaled = self.scaler_x.fit_transform(x_train_flat).astype(np.float32)
            self.x_test = torch.from_numpy(x_train_scaled).reshape(self.x_test.shape)
        elif self.x_test is not None:
            self.x_test = torch.from_numpy(
                self.scaler_x.fit_transform(self.x_test).astype(np.float32))
        
    # Normalize Targets
    def normalize_train_test_y(self):
        self.scaler_y = StandardScaler(with_mean=True, with_std=True)
        self.y_train = torch.from_numpy(
            self.scaler_y.fit_transform(self.y_train).astype(np.float32))
        self.y_test = torch.from_numpy(
            self.scaler_y.transform(self.y_test).astype(np.float32))

    # Return Train/Test Dataset
    def return_dataset(self, split="train"):
        if split == "train":
            if self.x_train is not None and self.y_train is not None:
                if len(self.x_train.shape) == 3:
                    x_flat = self.x_train.reshape(-1, self.x_train.shape[-1])
                    y_flat = self.y_train.reshape(-1, self.y_train.shape[-1]) if len(self.y_train.shape) == 3 else self.y_train
                    train_dataset = torch.cat((x_flat, y_flat), dim=1)
                else:
                    train_dataset = torch.cat((self.x_train, self.y_train), dim=1)
            else:
                train_dataset = None

            return train_dataset
        else:
            if self.x_test is not None and self.y_test is not None:
                if len(self.x_test.shape) == 3:
                    x_flat = self.x_test.reshape(-1, self.x_test.shape[-1])
                    y_flat = self.y_test.reshape(-1, self.y_test.shape[-1]) if len(self.y_test.shape) == 3 else self.y_test
                    test_dataset = torch.cat((x_flat, y_flat), dim=1)
                else:
                    test_dataset = torch.cat((self.x_test, self.y_test), dim=1)
            else:
                test_dataset = self.x_test  # safe fallback when y_test is missing

            return test_dataset

    # Summarize Dataset
    def summary_dataset(self, split="train"):
        if split == "train":
            return {'n_samples': self.train_n_samples, 'dim_x': self.train_dim_x, 'dim_y': self.train_dim_y}
        else:
            return {'n_samples': self.test_n_samples, 'dim_x': self.test_dim_x, 'dim_y': self.test_dim_y}


class Dataset(object):
    def __init__(self, seed, n_samples):
        self.seed = seed
        self.n_samples = n_samples
        self.eps_samples = None
        utils.set_random_seed(self.seed)

    @abc.abstractmethod
    def create_train_test_dataset(self):
        pass

    def create_noises(self, noise_dist):
        """
        Ref: https://pytorch.org/docs/stable/distributions.html:param noise_dist: {"noise_type": "norm", "loc": 0., "scale": 1.}
	loc: Mean value, scale: STD
        """
        print("Create noises using the following parameters:")
        print(noise_dist)
        noise_type = noise_dist.get("noise_type", "norm")
        if noise_type == "t":		
            dist = torch.distributions.studentT.StudentT(df=noise_dist.get("df", 10.), loc=noise_dist.get("loc", 0.0),
                                                         scale=noise_dist.get("scale", 1.0))
        elif noise_type == "unif":
            dist = torch.distributions.uniform.Uniform(low=noise_dist.get("low", 0.), high=noise_dist.get("high", 1.))
        elif noise_type == "Chi2":
            dist = torch.distributions.chi2.Chi2(df=noise_dist.get("df", 10.))
        elif noise_type == "Laplace":
            dist = torch.distributions.laplace.Laplace(loc=noise_dist.get("loc", 0.), scale=noise_dist.get("scale", 1.))
        else:  # noise_type == "norm"
            dist = torch.distributions.normal.Normal(loc=noise_dist.get("loc", 0.), scale=noise_dist.get("scale", 1.))

        self.eps_samples = dist.sample((self.n_samples, 1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='JSS solver.')
    parser.add_argument('-nmachine', default=10, type=int, help='Number of machines')
    parser.add_argument('-njob', default=10, type=int, help='Number of jobs')
    parser.add_argument('-duedate', default=1.3, type=float, help='Due date allowance')  # 1.3, 1.5, 1.6
    parser.add_argument('-seed', default=10, type=int, help='Random seed')
    parser.add_argument('-obj', default="twt", type=str, help='Objective function')  # "cmax", "twt", "tmax"
    parser.add_argument('-output_dir', default="../training_data", type=str, help='Directory to save data')
    args = parser.parse_args()

    nmachine = args.nmachine
    njob = args.njob
    obj = args.obj
    h = args.duedate
    output_dir = args.output_dir

    # Define directory paths
    dataset_name = f"JSS_{obj}_nm{nmachine}_nj{njob}_h{h}"
    _DATA_DIRECTORY_PATH = os.path.join(output_dir, "JSS_Datasets", dataset_name)

    # Define file paths
    _DATA_FILE = os.path.join(_DATA_DIRECTORY_PATH, "data_1.txt")
    _INDEX_FEATURES_FILE = os.path.join(_DATA_DIRECTORY_PATH, "index_features.txt")
    _INDEX_TARGET_FILE = os.path.join(_DATA_DIRECTORY_PATH, "index_target.txt")

    # Create necessary directories
    os.makedirs(_DATA_DIRECTORY_PATH, exist_ok=True)

    # Initialize list for dataset storage
    dataset_list = []

    for seed in range(0, 100):
        disjunctive_raw_features, labels, optobj, _seed,data_with_seed = JSSGenerator.sample_jss(
            nmachines=nmachine, njobs=njob, h=h, objective=obj, seed=args.seed + 10 * seed
        )
        size = len(labels)

        # Stack features and labels together
        #data_raw = np.hstack((data_with_seed))
        #print("dimension = ",data_with_seed.ndim)

        # Append to dataset list
        dataset_list.append(data_with_seed)

        print(f"Complete solving instance #{_seed}")

    # Concatenate all generated datasets into one file
    dataset_array = np.vstack(dataset_list)
    np.savetxt(_DATA_FILE, dataset_array, fmt="%.6f")

    # Define feature and target indices
    num_features = dataset_array.shape[1] - 1  # Number of features (excluding label)
    feature_indices = list(range(num_features-1))  # Feature indices
    target_index = num_features-1  # Last column is the target

    # Save feature and target indices
    np.savetxt(_INDEX_FEATURES_FILE, feature_indices, fmt="%d")
    np.savetxt(_INDEX_TARGET_FILE, [target_index], fmt="%d")
    split_train_test(_DATA_DIRECTORY_PATH, "data_1.txt", test_size=0.2)

    print(f"Dataset saved at: {_DATA_FILE}")
    print(f"Feature indices saved at: {_INDEX_FEATURES_FILE}")
    print(f"Target index saved at: {_INDEX_TARGET_FILE}")
