#Experiment configuration and tools

#Primary sensing budgets
TARGET_ELECTRODE_COUNTS = (2, 4, 6, 8, 19)
REDUCED_ELECTRODE_COUNTS = (2, 4, 6, 8)

#Detailed linear electrode characterization
LINEAR_SELECTION_COUNTS = tuple(range(2, 9))
LINEAR_EVALUATION_COUNTS = LINEAR_SELECTION_COUNTS + (19,)

#Historical preliminary experiments
PRELIMINARY_ELECTRODE_COUNTS = (2, 4, 6, 8, 12, 19)

#Linear decoder settings
LINEAR_LAG_START_MS = 0
LINEAR_LAG_END_MS = 400

#Decision windows
PRIMARY_WINDOW_S = 2
BASELINE_WINDOW_S = 60

#Practical AAD evaluation
EVALUATION_WINDOWS_S = (1, 2, 5, 10, 60)

#Full-montage baseline evaluation
BASELINE_EVALUATION_WINDOWS_S = tuple(sorted(set(EVALUATION_WINDOWS_S + (BASELINE_WINDOW_S,))))

#Electrode selection and optimization
GREEDY_SELECTION_WINDOW_S = PRIMARY_WINDOW_S
GREEDY_EVALUATION_WINDOWS_S = BASELINE_EVALUATION_WINDOWS_S
CNN_SELECTION_WINDOW_S = PRIMARY_WINDOW_S
RANDOM_CONTROL_WINDOW_S = PRIMARY_WINDOW_S
PARETO_WINDOW_S = PRIMARY_WINDOW_S

#Random-placement controls
N_RANDOM_CONFIGURATIONS = 1000
#Reproducibility
RANDOM_SEED = 2026

#CNN architecture settings
CNN_INPUT_SAMPLES = 20

CNN_BUDGETS = {
    "low": {"F1": 2, "D": 2, "F2": 4},
    "medium": {"F1": 4, "D": 4, "F2": 16},
    "high": {"F1": 8, "D": 8, "F2": 64}
}