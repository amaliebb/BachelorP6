import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

Data = pd.read_csv("mouse_data.csv", skiprows=1, engine='python')
data_df = pd.DataFrame(
    data={"Mouse1": Data.mouse1, "Mouse2": Data.mouse2, "Mouse3": Data.mouse3, "Mouse4": Data.mouse4,
              "Mouse5": Data.mouse5, "Mouse6": Data.mouse6, "Mouse7": Data.mouse7, "Mouse8": Data.mouse8})
new_df = data_df.loc[[0, 4, 7, 11]]

area_df = np.pi * ((3 * new_df) / (4 * np.pi)) ** (2 / 3)
area_matrix = area_df.T.values

days = [0, 4, 7, 11]

average_values = np.mean(area_matrix, axis=0)

plt.figure(figsize=(12, 7))

for mouse_name, areas in area_df.items():
    plt.plot(days, areas, marker='o', markersize=4, lw=1.5, alpha=0.7, label=mouse_name)

plt.plot(days, average_values, color='black', marker='s', markersize=7, lw=4, label='Observed Mean', zorder=10)

plt.xlabel('Day')
plt.ylabel('Tumor Area ($mm^2$)')
plt.title('Tumor Growth')

plt.xticks(days)
plt.grid(True, linestyle='--', alpha=0.3)
plt.legend()
plt.tight_layout()

plt.show()