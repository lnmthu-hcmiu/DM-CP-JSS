# DM-CP for Job Shop Scheduling

This repository contains the official implementation of the paper **“Guiding Constraint Programming by Diffusion-Based Interval Prediction and Ranking for Enhancing Combinatorial Optimization”** by **Luu Nguyen Minh Thu, Nguyen Van Hop, and Su Nguyen**.

## How to Run

### Dependencies

The implementation requires Python and the following libraries: PyTorch, NumPy, pandas, scikit-learn, SciPy, Matplotlib, PyYAML, TensorBoard, and Google OR-Tools.

### Usage

The main source files are organized as follows:

- `data_loader.py`: Generate JSS instances and prepare training and testing datasets.
- `main.py`: Train and evaluate the diffusion model and execute the ranking–CP pipeline.
- `card_regression.py`, `model.py`, `diffusion_utils.py`: Implement diffusion-model training, sampling, and prediction.
- `interval_ranking.py`: Rank operations based on predicted bounds to guide CP variable ordering.
- `CP_Solver.py`: Solve JSS instances using CP-SAT.
- `utils.py`, `ema.py`: Provide supporting utilities and exponential moving average functionality.

Model hyperparameters, dataset specifications, and experimental settings are defined in `jss_instance1.yml`.
