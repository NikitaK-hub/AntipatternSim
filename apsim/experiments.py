"""Серии прогонов и статистическая обработка результатов."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.formula.api import ols
from statsmodels.stats.diagnostic import lilliefors
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.oneway import anova_oneway

from .analytic import mmc, solve
from .model import Params, run_once

ALPHA = 0.05


def run_many(params, progress=None):
    out = []
    with ProcessPoolExecutor() as pool:
        for i, res in enumerate(pool.map(run_once, params), 1):
            out.append(res)
            if progress:
                progress(i, len(params))
    return out


def replicas(p, n, stream):
    """n копий набора параметров с независимыми зёрнами."""
    return [replace(p, seed=1000 * stream + i) for i in range(1, n + 1)]


def describe(x):
    x = np.asarray(x, float)
    half = stats.t.ppf(1 - ALPHA / 2, len(x) - 1) * stats.sem(x)
    d, p_norm = lilliefors(x, dist="norm")
    return {"n": len(x), "mean": x.mean(), "std": x.std(ddof=1),
            "min": x.min(), "max": x.max(), "half": half,
            "D": d, "p_norm": p_norm}


def required_n(sample, rel=0.05):
    """Наименьшее n: полуширина интервала не более rel от среднего."""
    mean, s = np.mean(sample), np.std(sample, ddof=1)
    n = 2
    while stats.t.ppf(1 - ALPHA / 2, n - 1) * s / n ** 0.5 > rel * mean:
        n += 1
    return n


def one_way(groups):
    """ANOVA, проверка предпосылок и устойчивые критерии."""
    names = list(groups)
    data = [np.asarray(groups[k]) for k in names]
    every = np.concatenate(data)
    k, total = len(data), len(every)
    ssb = sum(len(g) * (g.mean() - every.mean()) ** 2 for g in data)
    ssw = sum(((g - g.mean()) ** 2).sum() for g in data)
    f = (ssb / (k - 1)) / (ssw / (total - k))
    welch = anova_oneway(data, use_var="unequal")
    labels = np.repeat(names, [len(g) for g in data])
    tukey = pairwise_tukeyhsd(every, labels, ALPHA)
    return {"ssb": ssb, "ssw": ssw, "dfb": k - 1, "dfw": total - k, "F": f,
            "p": stats.f.sf(f, k - 1, total - k),
            "F_cr": stats.f.ppf(1 - ALPHA, k - 1, total - k),
            "eta2": ssb / (ssb + ssw), "levene": stats.levene(*data),
            "welch": (welch.statistic, welch.pvalue),
            "kruskal": stats.kruskal(*data), "tukey": str(tukey),
            "describe": {n: describe(g) for n, g in zip(names, data)}}


def two_way(frame, response):
    """Двухфакторный дисперсионный анализ с взаимодействием."""
    model = ols(f"{response} ~ C(A) * C(B)", data=frame).fit()
    table = sm.stats.anova_lm(model, typ=2)
    crit = [stats.f.ppf(1 - ALPHA, df, model.df_resid) for df in table["df"]]
    table["F_cr"] = crit
    table["eta2"] = table["sum_sq"] / table["sum_sq"].sum()
    return table


def verification(n=10, progress=None):
    """Э0: модель в режиме M/M/c против формулы Эрланга C."""
    lams, c, service = (20, 28, 34), 2, 50.0
    plan = []
    for j, lam in enumerate(lams):
        p = Params(lam=lam, verify=True, c_db=c, verify_service=service,
                   horizon=2000, warmup=200)
        plan += replicas(p, n, 10 + j)
    res = run_many(plan, progress)
    rows = []
    for j, lam in enumerate(lams):
        part = res[j * n:(j + 1) * n]
        wq = describe([r["W_db"] for r in part])
        lq = np.mean([r["W_db"] / 1000 * lam for r in part])
        theory = mmc(lam, 1000 / service, c)
        rows.append({"lam": lam, "rho": lam * service / 1000 / c,
                     "wq_t": theory[0] * 1000, "wq_m": wq["mean"],
                     "lo": wq["mean"] - wq["half"],
                     "hi": wq["mean"] + wq["half"],
                     "lq_t": theory[1], "lq_m": lq})
    return rows


def against_analytic(n=20, base=Params(), progress=None):
    codes = ("S0", "S1", "S2", "S3")
    plan = []
    for j, code in enumerate(codes):
        plan += replicas(base.scenario(code), n, 20 + j)
    res = run_many(plan, progress)
    out = {}
    for j, code in enumerate(codes):
        part = res[j * n:(j + 1) * n]
        mean = {key: float(np.mean([r[key] for r in part])) for key in part[0]}
        out[code] = {"model": mean, "theory": solve(base.scenario(code)),
                     "half": describe([r["T"] for r in part])["half"]}
    return out


def experiment1(n=0, base=Params(), progress=None):
    """Э1: влияние сценария (сочетания антипаттернов) на среднее время."""
    codes = ("S0", "S1", "S2", "S3")
    pilot_n = 10
    pilot = run_many([q for j, c in enumerate(codes)
                      for q in replicas(base.scenario(c), pilot_n, 30 + j)],
                     progress)
    need = [required_n([r["T"] for r in pilot[j * pilot_n:(j + 1) * pilot_n]])
            for j in range(4)]
    n = n or max(max(need), pilot_n)
    res = run_many([q for j, c in enumerate(codes)
                    for q in replicas(base.scenario(c), n, 40 + j)], progress)
    groups = {c: [r["T"] for r in res[j * n:(j + 1) * n]]
              for j, c in enumerate(codes)}
    return {"need": dict(zip(codes, need)), "n": n, "groups": groups,
            "stat": one_way(groups)}


def factorial_plan(levels_a, levels_b, make, n, response, stream,
                   progress=None):
    cells = [(a, b) for a in levels_a for b in levels_b]
    plan = [q for j, (a, b) in enumerate(cells)
            for q in replicas(make(a, b), n, stream + j)]
    res = run_many(plan, progress)
    frame = pd.DataFrame([{"A": cells[i // n][0], "B": cells[i // n][1],
                           "y": r[response]} for i, r in enumerate(res)])
    frame["logy"] = np.log(frame["y"])
    return {"frame": frame, "table": two_way(frame, "logy"),
            "means": frame.groupby(["A", "B"])["y"].agg(["mean", "sem"]),
            "levene": stats.levene(*[g["logy"] for _, g
                                     in frame.groupby(["A", "B"])])}


def experiment2(n=20, base=Params(lam=20), progress=None):
    """Э2: 2×2 - антипаттерны АП-1 и АП-2, отклик T95."""
    return factorial_plan(
        (True, False), (True, False),
        lambda a, b: replace(base, busy_db=a, extraneous=b),
        n, "T95", 50, progress)


def experiment3(n=20, base=Params(), progress=None):
    """Э3: можно ли заменить рефакторинг добавлением ядер СУБД."""
    return factorial_plan(
        ("S0", "S3"), (2, 3, 4),
        lambda a, b: replace(base.scenario(a), c_db=b),
        n, "T", 60, progress)


def load_sweep(lams, n=10, progress=None):
    codes = ("S0", "S1", "S2", "S3")
    base = Params()
    cells = [(c, lam) for c in codes for lam in lams
             if lam < 0.97 * solve(replace(base.scenario(c), lam=1))["lam_max"]]
    plan = [q for j, (c, lam) in enumerate(cells)
            for q in replicas(replace(base.scenario(c), lam=lam), n, 100 + j)]
    res = run_many(plan, progress)
    out = {}
    for j, cell in enumerate(cells):
        part = res[j * n:(j + 1) * n]
        out[cell] = {k: float(np.mean([r[k] for r in part])) for k in part[0]}
    return out
