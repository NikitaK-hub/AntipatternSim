"""Приближённый аналитический расчёт сети (формулы Эрланга C и Аллена–Куна)."""
from math import factorial


def erlang_c(c, a):
    rho = a / c
    tail = a ** c / (factorial(c) * (1 - rho))
    return tail / (sum(a ** k / factorial(k) for k in range(c)) + tail)


def mmc(lam, mu, c):
    """Wq (с) и Lq для системы M/M/c."""
    wq = erlang_c(c, lam / mu) / (c * mu - lam)
    return wq, lam * wq


def demands(p, k):
    """Средние времена обслуживания запроса класса k по посещениям, мс."""
    n = p.rows_all[k] if p.extraneous else p.rows_need[k]
    logic = p.t_logic[k]
    return {
        "app": [p.t_parse,
                p.t_post + p.g * n + (0 if p.busy_db else logic)],
        "db": [p.t0 + p.a * n + (logic if p.busy_db else 0)],
        "disk": [p.t_io + p.b * n],
        "net": [p.t_net + n * p.row_kb / p.bandwidth],
    }


def solve(p):
    servers = {"app": p.c_app, "db": p.c_db, "disk": p.c_disk, "net": p.c_net}
    table = [demands(p, k) for k in range(3)]
    out, total, limits = {}, 0.0, {}
    for key, c in servers.items():
        visits = len(table[0][key])
        first = sum(q * sum(t[key]) for q, t in zip(p.mix, table))
        mean = first / visits
        second = sum(q * 2 * x * x for q, t in zip(p.mix, table)
                     for x in t[key]) / visits
        cs2 = second / mean ** 2 - 1
        rate = p.lam * visits / 1000          # посещений в мс
        rho = rate * mean / c
        out["rho_" + key] = rho
        limits[key] = c * 1000 / first
        if rho >= 1:
            total = float("inf")
        else:
            wq = erlang_c(c, rate * mean) * mean / (c * (1 - rho))
            total += visits * (wq * (1 + cs2) / 2 + mean)
    out["T"] = total
    out["lam_max"] = min(limits.values())
    out["bottleneck"] = min(limits, key=limits.get)
    out["V"] = p.row_kb * sum(
        q * (p.rows_all[k] if p.extraneous else p.rows_need[k])
        for k, q in enumerate(p.mix))
    return out
