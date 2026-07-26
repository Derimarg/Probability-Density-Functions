import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

# Define distribution parameters
mu = 0 # Mean
sigma = 1 # Standard Deviation

# Generate x values across 4 standard deviations
x = np.linspace(mu - 4 * sigma, mu + 4 * sigma, 1000)

# Calculate PDF and CDF values
pdf_y = norm.pdf(x, loc=mu, scale=sigma)
cdf_y = norm.cdf(x, loc=mu, scale=sigma)

# Create side-by-side plots
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# --- Plot 1: PDF ---
axes[0].plot(
    x,
    pdf_y,
    color="#1f77b4",
    linewidth=2.5,
    label=r"$f(x) = \frac{1}{\sqrt{2\pi}} e^{-x^2 / 2}$",
)
axes[0].fill_between(x, pdf_y, color="#1f77b4", alpha=0.25)
axes[0].set_title("Standard Normal PDF ($f(x)$)", fontsize=13, fontweight="bold")
axes[0].set_xlabel("x (Standard Deviations)", fontsize=11)
axes[0].set_ylabel("Probability Density", fontsize=11)
axes[0].set_ylim(0, 0.45)
axes[0].grid(True, linestyle="--", alpha=0.6)
axes[0].legend(fontsize=11, loc="upper right")

# Annotate Peak
axes[0].annotate(
    rf"Peak Density at Mean: ($\mu={mu}$)" + "\n" + rf"$f(0) \approx {norm.pdf(0):.3f}$",
    xy=(0, norm.pdf(0)),
    xytext=(0.8, 0.35),
    arrowprops=dict(facecolor="black", shrink=0.05, width=1, headwidth=6),
    fontsize=9,
)

# --- Plot 2: CDF ---
axes[1].plot(
    x,
    cdf_y,
    color="#2ca02c",
    linewidth=2.5,
    label=r"$F(x) = P(X \leq x) = \int_{-\infty}^{x} f(t) dt$",
)
axes[1].axhline(
    0.5, color="red", linestyle=":", linewidth=1.5, label="50% Median (x=0)"
)
axes[1].set_title("Standard Normal CDF ($F(x)$)", fontsize=13, fontweight="bold")
axes[1].set_xlabel("x (Standard Deviations)", fontsize=11)
axes[1].set_ylabel(r"Cumulative Probability $P(X \leq x)$", fontsize=11)
axes[1].set_ylim(-0.05, 1.05)
axes[1].grid(True, linestyle="--", alpha=0.6)
axes[1].legend(fontsize=10, loc="upper left")

# Annotate Median Point
axes[1].annotate(
    r"Median: $F(0) = 0.50$",
    xy=(0, 0.5),
    xytext=(0.8, 0.35),
    arrowprops=dict(facecolor="black", shrink=0.05, width=1, headwidth=6),
    fontsize=9,
)

plt.tight_layout()
plt.savefig("plots/normal_pdf_cdf.png", dpi=300)
plt.show()