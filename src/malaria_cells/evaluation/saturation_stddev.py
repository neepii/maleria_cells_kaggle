import numpy as np
from scipy.stats import ks_2samp, mannwhitneyu, skew

from malaria_cells.evaluation.common import create_samples

"""
Не верю в этот признак :|, несмотря что дают критерии
(однако он слабый по сравнению с другими признаками,
работающие с насыщенностью)
"""

if __name__ == "__main__":
    parasitized, uninfected = create_samples("stddev_saturation")

    stat, p_value = mannwhitneyu(parasitized, uninfected, nan_policy="omit")

    n1 = np.sum(~np.isnan(parasitized))
    n2 = np.sum(~np.isnan(uninfected))

    auc_raw = stat / (n1 * n2)
    auc_strength = max(auc_raw, 1 - auc_raw)

    skewness_parasitized = skew(parasitized)
    skewness_uninfected = skew(uninfected)
    # https://pmc.ncbi.nlm.nih.gov/articles/PMC12366075/pdf/13040_2025_Article_465.pdf
    print(f"Skewness parasitized: {skewness_parasitized}")
    print(f"Skewness uninfected:  {skewness_uninfected}")

    print(f"Directional AUC: {auc_raw:.4f}")
    print(f"Separation AUC:  {auc_strength:.4f}")
    print(f"P-value:  {p_value:.4f}")
    alpha = 0.05
    if p_value < alpha:
        print("Significant difference between groups (reject H0)")
    else:
        print("No significant difference (fail to reject H0)")

    stat, p_value = ks_2samp(parasitized, uninfected, nan_policy="omit")

    print(f"KS Statistic (D):     {stat:.4f}")
    print(f"P-value:              {p_value:.4e}")

    if stat < 0.15:
        print("Weak separation (D < 0.15) — likely too weak as a standalone feature")
    else:
        print("Meaningful distributional shift detected")
