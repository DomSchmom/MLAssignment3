import pandas as pd
from statsmodels.tsa.stattools import adfuller

def decide_stationarity(series, name="series", alpha=0.03):

    x = pd.Series(series).astype(float).dropna()

    adf_result = adfuller(x, regression="c", autolag="AIC")
    adf_stat, adf_pval = adf_result[0], adf_result[1]

    is_stationary = adf_pval < alpha
    verdict = "Likely stationary" if is_stationary else "Likely non-stationary (consider differencing/log-returns)"

    print(f"\n=== {name} ===")
    print(f"ADF test: statistic={adf_stat:.3f}, p-value={adf_pval:.4f}")
    print(f"Verdict: {verdict}")

    return {
        "is_stationary": is_stationary,
        "adf_pvalue": adf_pval,
        "verdict": verdict
    }
