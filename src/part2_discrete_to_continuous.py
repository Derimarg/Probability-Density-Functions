import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binom, norm

# Define Binomial parameters
n = 50 # Number of trials
p = 0.4 # Probability of success

# Check Devore's condition for normal approximation: np >= 10 and n(1-p) >= 10
# Here: np = 20 >= 10 and n(1-p) = 30 >= 10 (valid approximation!)

# Calculate Exact Binomial Mean and Variance
binom_mean = binom.mean(n, p)  # mu = n * p
binom_var = binom.var(n, p)  # sigma^2 = n * p * (1 - p)
binom_std = binom.std(n, p)  # sigma = sqrt(n * p * (1 - p))

# Generate Discrete x values for Binomial PMF
k_values = np.arange(0, n + 1)
binom_pmf = binom.pmf(k_values, n, p)

# Generate Continuous x values for Normal PDF Approximation using same mu and sigma
x_continuous = np.linspace(0, n, 1000)
norm_pdf = norm.pdf(x_continuous, loc=binom_mean, scale=binom_std)

# Plot the distributions
plt.figure(figsize=(10, 6))

# Discrete Distribution: Binomial PMF (Bar plot)
plt.bar(
    k_values,
    binom_pmf,
    width=0.6,
    alpha=0.6,
    color="#1f77b4",
    edgecolor="black",
    label=f"Discrete: Binomial PMF ($n={n}, p={p}$)",
)

# Continuous Distribution: Normal PDF Approximation (Smooth Curve)
plt.plot(
    x_continuous,
    norm_pdf,
    color="#d62728",
    linewidth=2.5,
    label=rf"Continuous: Normal PDF ($\mu={binom_mean:.1f}, \sigma={binom_std:.2f}$)",
)

# Customize plot layout
plt.title(
    "Transition from Discrete (Binomial) to Continuous (Normal) Distribution",
    fontsize=13,
    fontweight="bold",
)
plt.xlabel("Number of Successes ($x$)", fontsize=11)
plt.ylabel("Probability / Probability Density", fontsize=11)
plt.xlim(binom_mean - 4 * binom_std, binom_mean + 4 * binom_std)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend(fontsize=11, loc="upper right")

# Save figure to plots directory
plt.tight_layout()
plt.savefig("plots/binomial_normal_approximation.png", dpi=300)
plt.show()

# Print Comparison Output to Console
print(f"--- Distribution Parameter Comparison ---")
print(f"Binomial Mean (n*p):         {binom_mean:.4f}")
print(f"Normal Mean (mu):           {binom_mean:.4f}")
print(f"Binomial Variance (n*p*q):   {binom_var:.4f}")
print(f"Normal Variance (sigma^2):   {binom_var:.4f}")