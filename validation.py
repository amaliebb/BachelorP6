import numpy as np
from numba import njit, prange
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from cellularautomaton import radius_cells, initial_lattice, get_summaries
np.random.seed(123)

grid_size = 1500
hours = 337

Data = pd.read_csv("mouse_data.csv", skiprows=1, engine='python')
data_df = pd.DataFrame(
    data={"mouse1": Data.mouse1, "mouse2": Data.mouse2, "mouse3": Data.mouse3, "mouse4": Data.mouse4,
            "mouse5": Data.mouse5, "mouse6": Data.mouse6, "mouse7": Data.mouse7, "mouse8": Data.mouse8})
new_df = data_df.loc[[0, 4, 7, 11]]

area_df = np.pi * ((3 * new_df) / (4 * np.pi)) ** (2 / 3)
area_matrix = area_df.T.values
summaries, all_std = get_summaries(area_matrix)
day_0_obs = area_matrix[:, 0]

#New data for day 14
day14 = data_df.loc[14, "mouse1":"mouse6"]
day14_df = np.pi * ((3 * day14) / (4 * np.pi)) ** (2 / 3)
day14_matrix = day14_df.T.values

obs_mean14 = np.mean(day14_matrix)
obs_std14 = np.std(day14_matrix,ddof=1)
print(f"Observed mean day 14: {obs_mean14}")
print(f"Observed std day 14: {obs_std14}")
print(f"Individual observed tumor area at day 14: {day14_matrix}")


p_true = 0.8716

parameters = np.array([p_true for i in range(1,1001)])


@njit(fastmath=True)
def run_uniform(p_divide, initial_state, initial_count, initial_r, n, steps):
    """
    Runs a simulation of a tumor growing
    Input:
        p_divide: probability of division
        initial_state: initial states of cells
        initial_count: initial count of tumor states
        initial_r = initial radius of tumor
        n: length of lattice
        steps: number of steps
    Returns:
        int: tumor area at day 14
    """
    states = initial_state.copy()
    current_count = initial_count
    c = n // 2
    area = 0

    probabilities = np.array([1.0 - (1.0 - p_divide/24) ** k for k in range(25)])

    x_min, x_max = max(0, c - int(initial_r) + 5), min(n - 1, c + int(initial_r) + 5)
    y_min, y_max = max(0, c - int(initial_r) + 5), min(n - 1, c + int(initial_r) + 5)

    for step in range(steps):
        if step == 336:
            area = current_count / 10000

        box_cells = (x_max - x_min + 1) * (y_max - y_min + 1)

        for _ in range(box_cells):
            x = np.random.randint(x_min, x_max + 1)
            y = np.random.randint(y_min, y_max + 1)

            if states[x, y] == 0:
                x_s, x_e = max(0, x - 2), min(n, x + 3)
                y_s, y_e = max(0, y - 2), min(n, y + 3)

                k = np.sum(states[x_s:x_e, y_s:y_e])
                if k > 0:
                    if np.random.random() < probabilities[k]:
                        states[x, y] = 1
                        current_count += 1

                        if x <= x_min + 1: x_min = max(0, x_min - 3)
                        if x >= x_max - 1: x_max = min(n - 1, x_max + 3)
                        if y <= y_min + 1: y_min = max(0, y_min - 3)
                        if y >= y_max - 1: y_max = min(n - 1, y_max + 3)
    return area

@njit
def run_prediction(p_divide, initial_areas, n, steps):
    """
    Runs 6 simulations of tumors growing
    Input:
        p_divide: probability of division
        initial_areas: list of possible initial areas
        n: length of lattice
        steps: number of steps
    Returns:
        array containing area of the 6 tumors at day 14
    """
    areas = np.zeros(6)

    for i in range(6):
        index = np.random.randint(0, len(initial_areas))
        area_start = initial_areas[index]
        r = radius_cells(area_start)

        start_lattice, start_count = initial_lattice(r, n)

        areas[i] = run_uniform(p_divide, start_lattice, start_count, r, n, steps)

    mean_area = np.mean(areas)

    return mean_area, areas


@njit(parallel=True)
def several_simulations(p_divides, initial_areas, n, steps, s):
    num_simulations = len(p_divides)
    sum_stats = np.zeros(num_simulations)
    areas = np.zeros((num_simulations, 6))

    for i in prange(num_simulations):
        sim_mean, sim_areas = run_prediction(p_divides[i], initial_areas, n, steps)
        sum_stats[i] = sim_mean
        areas[i] = sim_areas
    return sum_stats, areas

summary_saved, area_saved = several_simulations(parameters, day_0_obs, grid_size, hours, len(summaries))


sim_all_individual = area_saved.flatten()


mean_of_means = np.mean(summary_saved)
lower_PI_mean = np.percentile(summary_saved, 2.5)
upper_PI_mean = np.percentile(summary_saved, 97.5)
std_of_means = np.std(summary_saved, ddof=1)

print(f"Mean Area Day 14. Mean: {mean_of_means:.4f} | 95% Prediction Interval: [{lower_PI_mean:.4f}, {upper_PI_mean:.4f}] | Std: {std_of_means:.4f}")

mean_indiv = np.mean(sim_all_individual)
lower_PI_indiv = np.percentile(sim_all_individual, 2.5)
upper_PI_indiv = np.percentile(sim_all_individual, 97.5)
std_indiv = np.std(sim_all_individual, ddof=1)

print(f"Individual Area Day 14. Mean: {mean_indiv:.4f} | 95% Prediction Interval: [{lower_PI_indiv:.4f}, {upper_PI_indiv:.4f}] | Std: {std_indiv:.4f}")

mouse_colors = plt.cm.tab10(np.linspace(0, 1, 6))


plt.figure(figsize=(10, 6))
sns.histplot(summary_saved, kde=False, color='skyblue', label=f'Simulated')

plt.axvline(obs_mean14, color='red', linestyle='--', linewidth=3,
            label=f'Observed Mean: {obs_mean14:.4f}')
plt.axvline(mean_of_means, color='blue', lw=3,
            label=f'Simulated Mean: {mean_of_means:.4f}')


plt.axvline(lower_PI_mean, color='black', linestyle=':', linewidth=1.5, label=f'95% Prediction Interval: [{lower_PI_mean:0.4f},{upper_PI_mean:0.4f}]')
plt.axvline(upper_PI_mean, color='black', linestyle=':', linewidth=1.5)

plt.title("Mean Area Day 14")
plt.xlabel('Tumor Area (mm²)')
plt.ylabel('Frequency')
plt.legend()
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()


plt.figure(figsize=(10, 6))

sns.histplot(sim_all_individual, kde=False, color='lightgrey', label='Simulated')

for i, area in enumerate(day14_matrix):
    plt.scatter(area, 0, color=mouse_colors[i], zorder=5,
                label=f'Mouse {i + 1}', s=100, edgecolor='black', clip_on=False)

plt.axvline(obs_mean14, color='red', linestyle='--', linewidth=3,
            label=f'Observed Mean: {obs_mean14:.4f}')

plt.axvline(mean_of_means, color='blue', lw=3,
            label=f'Simulated Mean: {mean_of_means:.4f}')

plt.axvline(lower_PI_indiv, color='black', linestyle=':', alpha=0.7, label=f'95% Prediction Interval: [{lower_PI_indiv:0.4f},{upper_PI_indiv:0.4f}]')
plt.axvline(upper_PI_indiv, color='black', linestyle=':', alpha=0.7)

plt.title("Area Day 14")
plt.xlabel('Tumor Area (mm²)')
plt.ylabel('Frequency')
plt.legend()
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()