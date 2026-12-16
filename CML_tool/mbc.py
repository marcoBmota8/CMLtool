
import numpy as np

from sklearn.metrics import roc_auc_score

def mbc_simulation(y_pred, n_sim=1000, random_state=42, alpha=0.05):
    
    """
        Simulation-based compuration of the 
        model-based c-statistic for binary outcomes
        as originally proposed by Vergouwe et al. (2010)
        10.1093/aje/kwq223
    """
    
    p = np.asarray(y_pred)
    rng = np.random.default_rng(random_state)
    aucs = []

    for _ in range(n_sim):
        y_sim = rng.binomial(1, p)

        if len(np.unique(y_sim)) == 2:
            aucs.append(roc_auc_score(y_sim, p))

    return np.mean(aucs), np.std(aucs), np.quantile(aucs, [alpha/2, 1-alpha/2])

def mbc_analytic(y_pred):
    """
        Analytic computation of the 
        model-based c-statistic for binary outcomes
        as proposed by van Klaveren et al. 2016 
        10.1002/sim.6997
    """
    p = np.sort(np.asarray(y_pred, dtype=float))
    q = 1 - p

    cum_p = np.cumsum(p) - p
    cum_q = np.cumsum(q) - q

    numerator = np.sum(p * cum_q)
    denominator = np.sum(p * cum_q + q * cum_p)

    return numerator / denominator if denominator > 0 else np.nan

