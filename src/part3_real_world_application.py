import os
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# Ensure the 'plots' directory exists
os.makedirs("plots", exist_ok=True)

# Parameters of the voltage distribution
mu = 5.00          # Mean voltage in volts
sigma = 0.05       # Standard deviation in volts

# Acceptable operating range
lower_limit = 4.90
upper_limit = 5.10

# Voltage values for the graphs
v = np.linspace(4.70, 5.30, 1000)

# Calculate PDF and CDF values
pdf_values = norm.pdf(v, mu, sigma)
cdf_values = norm.cdf(v, mu, sigma)

# CDF values at the lower and upper limits
F_lower = norm.cdf(lower_limit, mu, sigma)
F_upper = norm.cdf(upper_limit, mu, sigma)

# Probability within and outside the acceptable range
prob_within = F_upper - F_lower
prob_outside = 1 - prob_within

# Display results
print("--- Part 3: Voltage Case Study Results ---")
print(f"F(4.90) = {F_lower:.4f}")
print(f"F(5.10) = {F_upper:.4f}")
print(f"P(4.90 <= V <= 5.10) = {prob_within:.4f}")
print(f"Percentage within range = {prob_within * 100:.2f}%")
print(f"P(V outside the range) = {prob_outside:.4f}")
print(f"Percentage outside range = {prob_outside * 100:.2f}%")

# ---------------- COMBINED GRAPH (1 ROW, 2 COLUMNS) ----------------

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# --- LEFT SUBPLOT: PDF ---
ax1.plot(v, pdf_values, linewidth=2, color="#1f77b4", label="Normal PDF")

# Shade acceptable operating range
mask = (v >= lower_limit) & (v <= upper_limit)
ax1.fill_between(
    v[mask],
    pdf_values[mask],
    color="#1f77b4",
    alpha=0.3,
    label=r"Acceptable range ($4.90 \leq V \leq 5.10$)",
)

# Vertical reference lines for PDF
ax1.axvline(
    mu, color="black", linestyle="--", linewidth=1.2, label=r"Mean ($\mu = 5.00\text{V}$)"
)
ax1.axvline(
    lower_limit,
    color="red",
    linestyle="--",
    linewidth=1.2,
    label="Lower limit = 4.90 V",
)
ax1.axvline(
    upper_limit,
    color="red",
    linestyle="--",
    linewidth=1.2,
    label="Upper limit = 5.10 V",
)

ax1.set_xlabel("Measured Voltage (V)", fontsize=11)
ax1.set_ylabel("Probability Density", fontsize=11)
ax1.set_title("PDF of Noisy Circuit Voltage", fontsize=13, fontweight="bold")
ax1.legend(fontsize=9, loc="upper right")
ax1.grid(True, linestyle="--", alpha=0.6)


# --- RIGHT SUBPLOT: CDF ---
ax2.plot(v, cdf_values, linewidth=2, color="#2ca02c", label="Normal CDF")

# Vertical reference lines for CDF
ax2.axvline(
    lower_limit,
    color="red",
    linestyle="--",
    linewidth=1.2,
    label="Lower limit = 4.90 V",
)
ax2.axvline(
    upper_limit,
    color="red",
    linestyle="--",
    linewidth=1.2,
    label="Upper limit = 5.10 V",
)

# Horizontal reference lines showing cumulative probabilities
ax2.axhline(
    F_lower, color="gray", linestyle=":", linewidth=1.2, label=f"F(4.90) = {F_lower:.4f}"
)
ax2.axhline(
    F_upper, color="gray", linestyle=":", linewidth=1.2, label=f"F(5.10) = {F_upper:.4f}"
)

# Mark CDF points
ax2.scatter(
    [lower_limit, upper_limit],
    [F_lower, F_upper],
    color="black",
    zorder=5,
    s=40,
)

ax2.set_xlabel("Measured Voltage (V)", fontsize=11)
ax2.set_ylabel("Cumulative Probability", fontsize=11)
ax2.set_title("CDF of Noisy Circuit Voltage", fontsize=13, fontweight="bold")
ax2.legend(fontsize=9, loc="upper left")
ax2.grid(True, linestyle="--", alpha=0.6)

# Save the combined figure as a single image
plt.tight_layout()
plt.savefig("plots/part3_voltage_combined.png", dpi=300)
plt.show()