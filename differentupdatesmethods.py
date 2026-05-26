import heapq
import numpy as np
import matplotlib.pyplot as plt
import random

n = 100
S = 50
center = n // 2
seed = 1
random.seed(seed)
np.random.seed(seed)

def initial_lattice():
    lattice = np.zeros((n, n), dtype=int)
    lattice[center, center] = 1
    return lattice


def neighbors(lattice, x, y):
    xmin, xmax = max(0, x - 1), min(n, x + 2)
    ymin, ymax = max(0, y - 1), min(n, y + 2)
    return np.sum(lattice[xmin:xmax, ymin:ymax]) - lattice[x, y]


# 1. Synchronous
def run_sync():
    states = initial_lattice()
    for _ in range(S):
        new_states = np.copy(states)
        for x in range(n):
            for y in range(n):
                if states[x, y] == 0:
                    k = neighbors(states, x, y)
                    if random.random() < (k / 8.0):
                        new_states[x, y] = 1
        states = new_states
    return states


# 2. Random Sweep
def run_sweep():
    states = initial_lattice()
    coordinates = [(x, y) for x in range(n) for y in range(n)]
    for _ in range(S):
        permutation = random.sample(coordinates,len(coordinates))
        for x, y in permutation:
            if states[x, y] == 0:
                k = neighbors(states, x, y)
                if random.random() < (k / 8.0):
                    states[x, y] = 1
    return states


# 3. Uniform Choice
def run_uniform():
    states = initial_lattice()
    N = n * n
    for _ in range(S):
        for _ in range(N):
            x, y = random.randint(0, n - 1), random.randint(0, n - 1)
            if states[x, y] == 0:
                k = neighbors(states, x, y)
                if random.random() < (k / 8.0):
                    states[x, y] = 1
    return states


# 4. Exponential Waiting Time
def run_exponential():
    states = initial_lattice()
    times = []
    for x in range(n):
        for y in range(n):
            initial_time = random.expovariate(1.0)
            heapq.heappush(times, (initial_time, (x, y)))

    while times:
        time_event, (x, y) = heapq.heappop(times)

        if time_event > S:
            break

        t = time_event

        if states[x, y] == 0:
            k = neighbors(states, x, y)
            if random.random() < (k / 8.0):
                states[x, y] = 1
        new_time = random.expovariate(1.0)
        heapq.heappush(times, (t + new_time, (x, y)))
    return states

def plot_results():
    results = [
        (run_sync(), "Synchronous"),
        (run_sweep(), "Random Sweep"),
        (run_uniform(), "Uniform Choice"),
        (run_exponential(), "Exponential Waiting Time")
    ]
    for lattice, name in results:
        grey_count = int(np.sum(lattice))
        print(f"{name:25} | Grey Nodes: {grey_count}")

    fig, axs = plt.subplots(2, 2, figsize=(12, 12), facecolor='white')
    fig.suptitle(f"Cellular Automaton States After {S} Sweeps", fontsize=22)

    X, Y = np.meshgrid(np.arange(n) - center, np.arange(n) - center)

    for ax, (lattice, title) in zip(axs.ravel(), results):
        mask = lattice == 1
        x_pts = X[mask]
        y_pts = Y[mask]

        ax_width = fig.get_size_inches()[0] * fig.dpi / 2
        marker_size = (ax_width / n * 0.7) ** 2

        ax.scatter(x_pts, y_pts, s=marker_size, color='grey', marker='o', edgecolors='none')

        ax.set_title(title, fontsize=18, pad=15)
        ax.set_aspect('equal')
        ax.set_xlim(-(center + 1), center + 1)
        ax.set_ylim(-(center + 1), center + 1)

        ticks = np.arange(-(n // 2), (n // 2) + 1)

        ax.set_xticks(ticks)
        ax.set_yticks(ticks)

        ax.grid(True, linestyle='-', color='gray', alpha=0.2)

        ax.set_xticklabels([])
        ax.set_yticklabels([])

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.show()


plot_results()
