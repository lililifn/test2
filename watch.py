import numpy as np
import matplotlib.pyplot as plt
import os

dampings = [0.05, 0.02, 0.01, 0.005, 0.002]
colors = ['#1f77b4', '#2ca02c', '#ff7f0e', '#d62728', '#9467bd']

plt.figure(figsize=(10, 6))

for i, damp in enumerate(dampings):
    file_name = f'ik_error_lambda_{damp}.npy'
    if os.path.exists(file_name):
        err = np.load(file_name)
        plt.plot(err, label=f'Lambda = {damp}', color=colors[i], linewidth=2.5)

# 画一条 1.0mm 的及格线
plt.axhline(y=1.0, color='black', linestyle='--', linewidth=2, label='Tolerance = 1.0 mm')

plt.title('Real GGThand IK Convergence for Different Dampings', fontsize=16)
plt.xlabel('Iterations', fontsize=14)
plt.ylabel('Mean Error (mm)', fontsize=14)
plt.xlim(0, 100)
plt.grid(True, linestyle='-.', alpha=0.5)
plt.legend(fontsize=12)
plt.tight_layout()
plt.savefig('Damping_Analysis.png', dpi=300)
plt.show()