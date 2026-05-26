from cellularautomaton import get_summaries, run_simulation
import numpy as np
import pandas as pd
from numba import njit, prange
import matplotlib.pyplot as plt
import seaborn as sns
np.random.seed(123)

grid_size = 1500
hours = 265

Data = pd.read_csv("mouse_data.csv", skiprows=1, engine='python')
data_df = pd.DataFrame(
    data={"mouse1": Data.mouse1, "mouse2": Data.mouse2, "mouse3": Data.mouse3, "mouse4": Data.mouse4,
            "mouse5": Data.mouse5, "mouse6": Data.mouse6, "mouse7": Data.mouse7, "mouse8": Data.mouse8})
new_df = data_df.loc[[0, 4, 7, 11]]

area_df = np.pi * ((3 * new_df) / (4 * np.pi)) ** (2 / 3)
area_matrix = area_df.T.values
summaries, all_std = get_summaries(area_matrix)
day_0_obs = area_matrix[:, 0]

p_true = 0.8685

parameters = np.array([p_true for i in range(1, 1001)])

@njit(parallel=True)
def several_simulations(p_divides, initial_areas, n, steps, s):
    num_simulations = len(p_divides)
    sum_stats = np.zeros((num_simulations, s))
    areas = np.zeros((num_simulations, 8, 4))

    for i in prange(num_simulations):
        sim_sum, sim_areas = run_simulation(p_divides[i], initial_areas, n, steps)
        sum_stats[i] = sim_sum
        areas[i] = sim_areas
    return sum_stats, areas

summary_saved, area_saved = several_simulations(parameters, day_0_obs, grid_size, hours, len(summaries))

#Plot of summary statistics comparison
areas = summary_saved[:, 0]
growth_rates = summary_saved[:, 1]
slopes = summary_saved[:, 2]

areas_mean = np.mean(areas, axis=0)
areas_lowerCI = np.percentile(areas, 2.5, axis=0)
areas_upperCI = np.percentile(areas, 97.5, axis=0)
areas_std = np.std(areas, ddof=1, axis=0)

growth_mean = np.mean(growth_rates, axis=0)
growth_lowerCI = np.percentile(growth_rates, 2.5, axis=0)
growth_upperCI = np.percentile(growth_rates, 97.5, axis=0)
growth_std = np.std(growth_rates, ddof=1, axis=0)

slopes_mean = np.mean(slopes, axis = 0)
slopes_lowerCI = np.percentile(slopes, 2.5, axis=0)
slopes_upperCI = np.percentile(slopes, 97.5, axis=0)
slopes_std = np.std(slopes, ddof=1,axis=0)

print(f"Areas. Mean: {areas_mean:.4f} | 95% Prediction Interval: [{areas_lowerCI:.4f}, {areas_upperCI:.4f}] | Std: {areas_std:.4f}")
print(f"Growth rates. Mean: {growth_mean:.4f} | 95% Prediction Interval: [{growth_lowerCI:.4f}, {growth_upperCI:.4f}] | Std: {growth_std:.4f}")
print(f"Slopes. Mean: {slopes_mean:.4f} | 95% Prediction Interval: [{slopes_lowerCI:.4f}, {slopes_upperCI:.4f}] | Std: {slopes_std:.4f}")


data_list = [areas, growth_rates, slopes]
observed_values = summaries
titles = ['Mean Area Day 11', 'Mean Growth Rate', 'Mean Log-linear Slope']

means = [areas_mean, growth_mean, slopes_mean]
lower_cis = [areas_lowerCI, growth_lowerCI, slopes_lowerCI]
upper_cis = [areas_upperCI, growth_upperCI, slopes_upperCI]

for i in range(len(data_list)):
    plt.figure(figsize=(8, 5))

    sns.histplot(data_list[i], kde=False, color='skyblue', label='Simulated')

    plt.axvline(observed_values[i], color='red', linestyle='--', linewidth=2, label=f'Observed Mean: {observed_values[i]:.4f}')

    plt.axvline(means[i], color='blue', lw=3, label=f'Simulated Mean: {means[i]:.4f}')

    plt.axvline(lower_cis[i], color='black', linestyle=':', linewidth=1.5,
                label=f'95% Prediction Interval: [{lower_cis[i]:.4f}, {upper_cis[i]:.4f}]')
    plt.axvline(upper_cis[i], color='black', linestyle=':', linewidth=1.5)

    plt.title(f"{titles[i]}", fontsize=18)

    plt.xlabel('Value', fontsize=14)
    plt.ylabel('Frequency', fontsize=14)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()

    plt.show()


#Plot of tumor growth comparison
all_sims_pooled = area_saved.reshape(-1, 4)

lower_bound = np.percentile(all_sims_pooled, 2.5, axis=0)
upper_bound = np.percentile(all_sims_pooled, 97.5, axis=0)
mean_sim = np.mean(all_sims_pooled, axis=0)
std_sim = np.std(all_sims_pooled, ddof=1, axis=0)

for i in range(4):
    print(f"Simulations Day {i+1}. Mean: {mean_sim[i]:.4f} | 95% Prediction Interval: [{lower_bound[i]:.4f}, {upper_bound[i]:.4f}] | Std: {std_sim[i]:.4f}")

days = [0, 4, 7, 11]

plt.figure(figsize=(12, 7))

for i in range(area_matrix.shape[0]):
    mouse_name = f"Mouse {i+1}"
    plt.plot(days, area_matrix[i, :], marker='o', markersize=4, lw=1.5, alpha=0.7, label=mouse_name)

observed_mean = np.mean(area_matrix, axis=0)
observed_std = np.std(area_matrix, ddof=1, axis=0)
print(f"Observed_mean: [{observed_mean[0]:.4f}, {observed_mean[1]:.4f}, {observed_mean[2]:.4f}, {observed_mean[3]:.4f}]")
print(f"Observed_std: [{observed_std[0]:.4f}, {observed_std[1]:.4f}, {observed_std[2]:.4f},{observed_std[3]:.4f}]")
plt.plot(days, observed_mean, color='black', marker='s', markersize=7, lw=3, label=f'Observed Mean', zorder=10)

plt.plot(days, mean_sim, color='blue', marker='s', markersize=7, lw=3, label=f'Simulated Mean', zorder=10)

plt.fill_between(days, lower_bound, upper_bound, color='skyblue', alpha=0.3,
                 label=f'95% Prediction Interval')

plt.xlabel('Day')
plt.ylabel('Tumor Area (mm²)')
plt.title('Tumor Growth: Simulations vs Observed Data')

plt.xticks(days)
plt.grid(axis='y', alpha=0.5)
plt.legend()
plt.tight_layout()
plt.show()