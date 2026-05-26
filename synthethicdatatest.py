import numpy as np
import pandas as pd
from numba import njit
from cellularautomaton import run_uniform, radius_cells, initial_lattice, several_simulations, get_summaries
from main import abc, distribution_prior, kernel_func, plot_posterior

grid_size = 1500
hours = 265
np.random.seed(123)

Data = pd.read_csv("mouse_data.csv", skiprows=1, engine='python')
data_df = pd.DataFrame(
    data={"mouse1": Data.mouse1, "mouse2": Data.mouse2, "mouse3": Data.mouse3, "mouse4": Data.mouse4,
            "mouse5": Data.mouse5, "mouse6": Data.mouse6, "mouse7": Data.mouse7, "mouse8": Data.mouse8})
new_df = data_df.loc[[0, 4, 7, 11]]

area_df = np.pi * ((3 * new_df) / (4 * np.pi)) ** (2 / 3)
area_matrix = area_df.T.values
summaries, all_std = get_summaries(area_matrix)
day_0_obs = area_matrix[:, 0]


@njit
def run_test_simulation(p_divide, initial_areas, n, steps):
    areas = np.zeros((8, 4))

    for i in range(8):
        index = np.random.randint(0, len(initial_areas))
        start_area = initial_areas[index]
        start_r = radius_cells(start_area)

        start_lattice, start_count = initial_lattice(start_r, n) #getting the initial lattice and initial number of cancer cells
        areas[i] = run_uniform(p_divide, start_lattice, start_count, start_r, n, steps)
    return areas

data = run_test_simulation(0.7, day_0_obs, grid_size, hours)

syn_summaries, syn_std = get_summaries(data)

print(syn_summaries)
print(syn_std)
print(all_std)

all_parameters, total_iterations, all_dist = abc(grid_size, syn_summaries, day_0_obs, syn_std, distribution_prior, several_simulations, 1000, kernel_func, 2, hours)

plot_posterior(all_parameters)
interval = np.percentile(all_parameters, [2.5, 97.5])
mean_theta2 = np.mean(all_parameters)
print(f"Accepted theta: {all_parameters} (Total iterations: {total_iterations})")
print(f"Distances: {all_dist}")
print(f"Mean of theta: {mean_theta2:.4f}")
print(f"Interval: {interval:.4f}")