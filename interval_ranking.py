import csv
import os
from typing import List, Tuple
import argparse

class BaseRanking:
    """ Handle file operations shared by the ranking methods. """
    def __init__(self, input_filepath: str, output_suffix: str):
        self.input_filepath = input_filepath
        # Create a distinct output path based on the suffix
        self.output_filepath = self.input_filepath.replace(
            "output_seed", f"{output_suffix}_output_seed"
        )
        self.header: List[str] = []
        self.full_data: List[List[str]] = []
        self.ranking: List[List[str]] = []
        
        self.load_full_data_from_file()

    def load_full_data_from_file(self):
        with open(self.input_filepath, "r", newline='') as f:
            reader = csv.reader(f, delimiter=',')
            self.header = next(reader)
            self.full_data = [row for row in reader]

    def add_job_ids(self):
        if "job_id" in self.header:
            return

        opid_counts = {}
        job_ids = []
        for row in self.full_data:
            opid = int(float(row[0]))  # opid is the first column
            if opid not in opid_counts:
                opid_counts[opid] = 0
            job_ids.append(str(opid_counts[opid]))
            opid_counts[opid] += 1
            
        for i, row in enumerate(self.full_data):
            row.insert(1, job_ids[i])
        self.header.insert(1, "job_id")
        
    def save_results(self):
        """Saves the ranked data to the output file."""
        # Ensure the output directory exists
        os.makedirs(os.path.dirname(self.output_filepath), exist_ok=True)
        with open(self.output_filepath, "w", newline='') as f:
            writer = csv.writer(f, delimiter=',')
            writer.writerow(self.header)
            writer.writerows(self.ranking)
        print(f"Saved: {self.output_filepath}")

class IntervalDominanceRanking(BaseRanking):
    def __init__(self, input_filepath: str, effect_factor: float = -1.0):
        super().__init__(input_filepath, "ranked")
        self.effect_factor = effect_factor
        
        self.add_job_ids() # Add job IDs before processing
        
        # Perform interval-specific ranking
        intervals = self._extract_intervals()
        updated_intervals = self._apply_effect_factors(intervals)
        dominance_scores = self._compute_dominant_scores(updated_intervals)
        self.ranking = self._rank_by_dominance(dominance_scores)

    def _extract_intervals(self) -> List[Tuple[int, float, float]]:
        return [(int(float(row[0])), float(row[-2]), float(row[-1])) for row in self.full_data]

    def _apply_effect_factors(self, intervals: List[Tuple[int, float, float]]) -> List[Tuple[int, float, float]]:
        return [(opid, self.effect_factor * ub, self.effect_factor * lb) for opid, lb, ub in intervals]

    def _compute_dominant_scores(self, updated_intervals: List[Tuple[int, float, float]]) -> List[List[int]]:
        n = len(updated_intervals)
        scores = [[0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i != j:
                    _, a_lower, a_upper = updated_intervals[i]
                    _, b_lower, b_upper = updated_intervals[j]
                    if (a_lower - b_lower) + (a_upper - b_upper) >= 0:
                        scores[i][j] = 1
        return scores

    def _rank_by_dominance(self, dominance_scores: List[List[int]]) -> List[List[str]]:
        dominance_totals = [sum(row) for row in dominance_scores]
        # Rank by sorting indices based on dominance totals (descending)
        ranked_indices = sorted(range(len(dominance_totals)), key=lambda i: dominance_totals[i], reverse=True)
        return [self.full_data[i] for i in ranked_indices]

class PointDominanceRanking(BaseRanking):
    def __init__(self, input_filepath: str):
        super().__init__(input_filepath, "ranked")
        
        self.add_job_ids() # Add job IDs before processing

        # Perform point-based ranking
        self.ranking = self.rank_by_mean_point()

    def rank_by_mean_point(self) -> List[List[str]]:
        """
        Ranks variables based on the mean of their lower and upper bounds.
        The mean point is calculated as (low_bound + up_bound) / 2.
        """
        # Calculate the mean point for each row
        mean_points = []
        for row in self.full_data:
            try:
                # Assumes last two columns are low_bound and up_bound
                low_bound = float(row[-2])
                up_bound = float(row[-1])
                mean_points.append((low_bound + up_bound) / 2.0)
            except (ValueError, IndexError) as e:
                print(f"Warning: Could not process row {row}. Error: {e}. Appending a very low value.")
                mean_points.append(float('-inf'))

        # Get indices of the data, then sort these indices based on the corresponding mean point
        # We sort in descending order (reverse=True) so higher mean points get a better rank (appear first)
        ranked_indices = sorted(range(len(self.full_data)), key=lambda i: mean_points[i], reverse=True)
        
        # Create the new ranked list using the sorted indices
        return [self.full_data[i] for i in ranked_indices]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rank variables using interval or point dominance.")
    parser.add_argument("--base_seed", type=int, default=..., help="Base seed value")
    parser.add_argument(
        "--ranking_type", 
        type=str, 
        default="interval", 
        choices=["interval", "point"],
        help="The type of ranking to perform: 'interval' or 'point'."
    )
    args = parser.parse_args()

    base_folder = "..."

    for split in range(10):
        for seed_idx in range(100):
            seed = args.base_seed + 10 * seed_idx
            file_path = os.path.join(base_folder, f"split_{split}", "predicted_outputs_by_seed",
                                     f"output_seed{seed}_split{split}.txt")
            if os.path.exists(file_path):
                ranker = None
                if args.ranking_type == 'interval':
                    ranker = IntervalDominanceRanking(file_path)
                elif args.ranking_type == 'point':
                    ranker = PointDominanceRanking(file_path)
                
                if ranker:
                    ranker.save_results()
            else:
                pass