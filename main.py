import numpy as np
import pandas as pd
import seaborn as sns
from cellularautomaton import several_simulations, get_summaries
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

def distribution_prior(a, b):
    """
    Drawing from prior distribution
    Input:
        a, b: range of uniform distribution
    Returns:
        float: random number between a and b
    """
    return np.random.uniform(a, b)

def dist(y_sim, y_obs, std_vector):
    """
    Finds the standardized Euclidean distance
    Input:
        y_sim: simulated data
        y_obs: observed data
        std_vector: standard deviation of observed data
    Returns:
        float: distance
    """
    weighted_diff = (y_sim - y_obs) / std_vector
    return np.sqrt(np.sum(weighted_diff ** 2))

def kernel_func(u):
    """
    Evaluates Epanechnikov kernel function
    Input:
        u: scaled distance of y_obs and y_sim
    Returns:
        float: kernel weight
    """
    if abs(u) > 1:
        return 0
    else:
        return 0.75*(1-u**2)

def abc(n, summary_obs, initial_areas, std, prior, simulator, target_n, kernel, h, steps):
    """
    Runs ABC Rejection Sampling Algorithm
    Input:
        n: length of lattice
        summary_obs: summary statistics of observed data
        initial_areas: list of possible initial areas
        std: array containing standard deviations of summary statistics
        prior: prior distribution
        simulator: simulator returning summary statistics of simulated data
        target_n: amount of wanted parameters
        kernel: kernel function
        h: scale parameter of kernel function
        steps: number of steps
    Returns:
        parameters: list of accepted parameters
        iterations: the amount of iterations
        dist_accepted: list of accepted distances
    """
    parameters = []
    dist_accepted = []
    iterations = 0

    max_ratio = 1
    k = (1/h) * kernel(0) * max_ratio

    while len(parameters) < target_n:
        batch_size = 8

        thetas = np.array([prior(0.5, 0.90) for _ in range(batch_size)]) #sampling parameters from the prior
        results = simulator(thetas, initial_areas, n, steps, len(summary_obs))
        for i in range(batch_size):
            iterations += 1

            summary_sim = results[i]
            theta = thetas[i]
            d = dist(summary_sim, summary_obs, std)
            u = d / h
            k_h = (1 / h) * kernel(u)
            t = len(parameters)
            print(f"Theta: {theta} | Dist: {d} | k_h: {k_h} | y_sim: {summary_sim} | iteration no.: {iterations} | Accepted: {t}", flush=True)
            accept_prob = (k_h / k)
            p = np.random.rand()
            if accept_prob > p:
                parameters.append(theta)
                dist_accepted.append(d)
                if len(parameters) >= target_n:
                    break
    return parameters, iterations, dist_accepted

def map_estimation(data):
    """
    Finds the MAP estimate from a list of data
    Input:
        data: list of data
    Returns:
        float: MAP estimate
    """
    kernel = gaussian_kde(data)

    x_range = np.linspace(min(data), max(data), 1000)

    kde_values = kernel(x_range)

    map_estimate = x_range[np.argmax(kde_values)]
    return map_estimate

def plot_posterior(parameters, a, b):
    """
    Plots posterior distribution
    Input:
        parameters: list of accepted parameters
        a: start interval prior distribution
        b: end interval prior distribution
    Returns:
        plot of posterior distribution
    """
    mean_theta = np.mean(parameters)
    ci_low, ci_high = np.percentile(parameters, [2.5, 97.5])
    map_theta = map_estimation(parameters)

    plt.figure(figsize=(10, 6))

    plt.hist(parameters, bins=15, color='skyblue', edgecolor='black',
             alpha=0.6, density=True, label='Accepted simulations')
    sns.kdeplot(parameters, color='navy', linewidth=2, label='Posterior density')

    prior_y_val = 1 / (b - a)
    plt.plot([a, b], [prior_y_val, prior_y_val], color='orange', linewidth=2,
             label=f'Prior (Uniform [{a}, {b}])')

    plt.axvline(mean_theta, color='red', linestyle='dashed', linewidth=2,
                label=f'MMSE estimate: {mean_theta:.4f}')

    plt.axvline(map_theta, color='green', linestyle='dashdot', linewidth=2,
                label=f'MAP estimate: {map_theta:.4f}')

    plt.axvline(ci_low, color='black', linestyle='dotted', alpha=0.5)
    plt.axvline(ci_high, color='black', linestyle='dotted', alpha=0.5,
                label=f'95% CI: [{ci_low:.2f}, {ci_high:.2f}]')

    plt.title('Posterior Distribution of $p_{divide}$')
    plt.xlabel('Probability of cell division ($p_{divide}$)')
    plt.ylabel('Density')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.xlim(a, b)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    grid = 1500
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

    day_0_values = area_matrix[:, 0]

    print(day_0_values)
    print(all_std)
    print(summaries)

    all_parameters, total_iterations, all_dist = abc(grid, summaries, day_0_values, all_std, distribution_prior,
                                                     several_simulations, 100, kernel_func, 1.5, hours)

    plot_posterior(all_parameters, 0.5, 1)
    interval = np.percentile(all_parameters, [2.5, 97.5])
    mean_theta2 = np.mean(all_parameters)
    print(f"Accepted theta: {all_parameters} (Total iters: {total_iterations})")
    print(f"Dist: {all_dist}")
    print(f"Mean of theta: {mean_theta2:.4f}")
    print(f"Interval: {interval:.4f}")