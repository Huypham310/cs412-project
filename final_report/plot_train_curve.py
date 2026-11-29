"""Plot the recorded SlowFast training curve. Numbers are copied from the eval json."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

epochs = list(range(8))
loss = [1.9040, 1.1075, 0.6830, 0.4421, 0.2339, 0.1224, 0.1225, 0.0708]
top1 = [31.5, 69.5, 87.6, 92.4, 95.4, 98.3, 97.7, 98.8]

fig, ax1 = plt.subplots(figsize=(6.4, 3.2))
ax1.plot(epochs, loss, color="#1f4e79", marker="o", label="Train loss")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Train loss")
ax1.set_xticks(epochs)
ax2 = ax1.twinx()
ax2.plot(epochs, top1, color="#c45911", marker="s", label="Train batch top-1")
ax2.set_ylabel("Train batch top-1 (%)")
ax2.set_ylim(0, 100)
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", frameon=False)
fig.tight_layout()
fig.savefig("figures/slowfast_train_curve.png", dpi=200)
print("wrote figures/slowfast_train_curve.png")
