import numpy as np
from numba import njit, prange

@njit(fastmath=True)
def radius_cells(a):
    """
    Calculates the radius of a tumor
    Input:
        a: area of tumor cells in mm^2
    Returns:
        float: radius of tumor measured in cells
    """
    area_mu = a * 1000000
    circle_radius = np.sqrt(area_mu / np.pi)
    return circle_radius / 10


@njit(fastmath=True)
def calculate_slope(x, y):
    """
    Calculates the slope 
    Input:
        x: list of days
        y: list of areas on the days
    Returns:
        float: slope
    """
    n_points = len(x)
    sum_x = np.sum(x)
    sum_y = np.sum(y)
    sum_xx = np.sum(x * x)
    sum_xy = np.sum(x * y)

    denominator = (n_points * sum_xx - sum_x ** 2)
    if denominator == 0:
        return 0.0
    return (n_points * sum_xy - sum_x * sum_y) / denominator

@njit(fastmath=True)
def initial_lattice(r, n):
    """
    Determines the states in the initial lattice
    Input:
        r: radius of tumor
        n: length of lattice
    Returns:
        lattice: array that contains the states in the initial lattice
        count: int that is the number of tumor cells
    """
    lattice = np.zeros((n, n), dtype=np.int8)
    c = n // 2
    count = 0
    r_int = int(r) + 1
    r_sq = r ** 2

    y_start, y_end = max(0, c - r_int), min(n, c + r_int)
    x_start, x_end = max(0, c - r_int), min(n, c + r_int)

    for i in range(y_start, y_end):
        for j in range(x_start, x_end):
            if (i - c) ** 2 + (j - c) ** 2 <= r_sq:
                lattice[i, j] = 1
                count += 1
    return lattice, count

@njit
def get_summaries(a):
    """
    Finds summary statistics
    Input:
        a: np.array of size 4 containing area of tumor

    Returns:
        sum_stats: np.array containing the summary statistics
        std_stats: standard deviation of summary statitics
    """
    areas = a
    day11 = areas[:, 3]
    summary_final = np.mean(day11)
    var_final = np.var(day11) * 8 / (8 - 1)
    std_final = np.sqrt(var_final)

    growth_means = np.zeros(8)
    for i in range(8):
        r1 = areas[i, 1] / areas[i, 0]
        r2 = areas[i, 2] / areas[i, 1]
        r3 = areas[i, 3] / areas[i, 2]
        growth_means[i] = (r1 + r2 + r3) / 3

    summary_growth = np.mean(growth_means)
    var_growth = np.var(growth_means) * 8 / (8 - 1)
    std_growth = np.sqrt(var_growth)

    x_axis = np.array([0.0, 4.0, 7.0, 11.0])
    slopes_vec = np.zeros(8)
    for i in range(8):
        y_vals = np.log(areas[i, :] + 1e-9)
        slopes_vec[i] = calculate_slope(x_axis, y_vals)
    summary_slope = np.mean(slopes_vec)
    var_slope = np.var(slopes_vec) * 8 / (8 - 1)
    std_slope = np.sqrt(var_slope)

    sum_stats = np.array([summary_final, summary_growth, summary_slope])
    std_stats = np.array([std_final / np.sqrt(8), std_growth / np.sqrt(8), std_slope / np.sqrt(8)])
    return sum_stats, std_stats

@njit(fastmath=True)
def run_uniform(p_divide, initial_states, initial_count, initial_r, n, sweeps):
    """
    Runs a simulation of a tumor growing
    Input:
        p_divide: probability of division
        initial_states: initial states of the nodes
        initial_count: initial count of tumor cells
        initial_r = initial radius of tumor
        n: length of lattice
        sweeps: number of sweeps
    Returns:
        array containing tumor areas at day 0, 4, 7 and 11
    """
    states = initial_states.copy()
    current_count = initial_count
    c = n // 2
    areas = np.zeros(4)

    probabilities = np.array([1.0 - (1.0 - p_divide/24) ** k for k in range(25)])

    x_min, x_max = max(0, c - int(initial_r) - 5), min(n - 1, c + int(initial_r) + 5)
    y_min, y_max = max(0, c - int(initial_r) - 5), min(n - 1, c + int(initial_r) + 5)
    for step in range(sweeps):
        if step == 0:
            areas[0] = current_count / 10000
        elif step == 96:
            areas[1] = current_count / 10000
        elif step == 168:
            areas[2] = current_count / 10000
        elif step == 264:
            areas[3] = current_count / 10000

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
    return areas

@njit
def run_simulation(p_divide, initial_areas, n, sweeps):
    """
    Runs 8 simulations of tumors growing
    Input:
        p_divide: probability of division
        initial_areas: list of possible initial areas
        n: length of lattice
        sweeps: number of sweeps
    Returns:
        array containing summary statistics of the areas of the 8 tumors
    """
    areas = np.zeros((8, 4))

    for i in range(8):
        index = np.random.randint(0, len(initial_areas))
        area_start = initial_areas[index]
        r = radius_cells(area_start)

        start_lattice, start_count = initial_lattice(r, n)

        areas[i] = run_uniform(p_divide, start_lattice, start_count, r, n, sweeps)

    sum_stats = get_summaries(areas)[0]

    return sum_stats

@njit(parallel=True)
def several_simulations(p_divides, initial_areas, n, sweeps, s):
    """
    Finds summary statistics of several tumors
    Input:
        p_divides: list of probabilities of division
        initial_areas: list of possible initial areas
        n: length of lattice
        steps: number of sweeps
        s: number of summary statistics
    Returns:
        array containing summary statistics of the several tumors
    """
    num_simulations = len(p_divides)
    results = np.zeros((num_simulations, s))

    for i in prange(num_simulations):
        results[i] = run_simulation(p_divides[i], initial_areas, n, sweeps)
    return results
