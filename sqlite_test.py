"""Эмпирическая проверка линейной зависимости времени от числа строк (АП-2)."""
import sqlite3
import statistics
import time

import numpy as np

SIZES = (100, 1000, 5000, 20000, 50000, 100000, 200000)


def measure(repeats=15):
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE orders(id INTEGER PRIMARY KEY, client INTEGER,"
               " total REAL, body TEXT)")
    db.executemany("INSERT INTO orders VALUES(?,?,?,?)",
                   ((i, i % 1000, i % 997, "x" * 500) for i in range(200000)))
    db.execute("CREATE INDEX ix_client ON orders(client)")

    def timed(job):
        samples = []
        for _ in range(repeats):
            start = time.perf_counter()
            job()
            samples.append((time.perf_counter() - start) * 1000)
        return statistics.median(samples)

    full = []
    for n in SIZES:
        def all_rows(n=n):
            rows = db.execute("SELECT * FROM orders LIMIT ?", (n,)).fetchall()
            [r for r in rows if r[1] == 7][:20]
        full.append((n, timed(all_rows)))
    indexed = timed(lambda: db.execute(
        "SELECT id, total FROM orders WHERE client = 7 LIMIT 20").fetchall())
    x, y = np.array(full).T
    slope, icpt = np.polyfit(x, y, 1)
    r2 = 1 - ((y - slope * x - icpt) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return {"full": full, "indexed": indexed, "slope": slope,
            "icpt": icpt, "r2": r2}


if __name__ == "__main__":
    print(measure())
