"""Имитационная модель антипаттернов Busy Database и Extraneous Fetching."""
import random
from dataclasses import dataclass, replace

import simpy

SCENARIOS = {"S0": (True, True), "S1": (False, True),
             "S2": (True, False), "S3": (False, False)}
SCENARIO_NAMES = {"S0": "оба антипаттерна", "S1": "устранён АП-1",
                  "S2": "устранён АП-2", "S3": "устранены оба"}
STATIONS = ("app", "db", "disk", "net")
STATION_NAMES = {"app": "CPU приложения", "db": "CPU СУБД",
                 "disk": "Диск СУБД", "net": "Сеть"}


@dataclass(frozen=True)
class Params:
    lam: float = 30.0                    # запросов в секунду
    mix: tuple = (0.6, 0.3, 0.1)         # доли классов T1, T2, T3
    rows_all: tuple = (5000, 300, 20000)  # читается строк при АП-2
    rows_need: tuple = (20, 3, 500)      # строк действительно нужно
    t_logic: tuple = (40.0, 20.0, 200.0)  # бизнес-логика, мс
    c_app: int = 4
    c_db: int = 2
    c_disk: int = 2
    c_net: int = 1
    pool: int = 50
    row_kb: float = 0.5
    bandwidth: float = 100.0             # КБ/мс
    t0: float = 2.0                      # CPU СУБД: база, мс
    a: float = 0.0015                    # CPU СУБД: на строку, мс
    t_io: float = 0.5
    b: float = 0.003
    t_net: float = 0.2
    t_parse: float = 1.5
    t_post: float = 0.5
    g: float = 0.002                     # обработка строки приложением, мс
    busy_db: bool = True
    extraneous: bool = True
    horizon: float = 600.0               # с
    warmup: float = 60.0                 # с
    seed: int = 1
    verify: bool = False                 # режим M/M/c
    verify_service: float = 50.0         # мс

    def scenario(self, code):
        busy, extra = SCENARIOS[code]
        return replace(self, busy_db=busy, extraneous=extra)


class Request:
    __slots__ = ("id", "type", "rows_needed", "rows_fetched", "logic_ms",
                 "arrival", "waits")

    def __init__(self, rid, rtype, needed, fetched, logic, arrival):
        self.id, self.type = rid, rtype
        self.rows_needed, self.rows_fetched = needed, fetched
        self.logic_ms, self.arrival = logic, arrival
        self.waits = {}

    def volume_kb(self, row_kb):
        return self.rows_fetched * row_kb


class Scenario:
    """Изменяет свойства запроса в зависимости от флагов антипаттернов."""

    def __init__(self, p):
        self.p = p

    def apply(self, rid, k, now):
        p = self.p
        fetched = p.rows_all[k] if p.extraneous else p.rows_need[k]
        return Request(rid, k, p.rows_need[k], fetched, p.t_logic[k], now)


class Resource:
    """Станция сети массового обслуживания с очередью FIFO."""
    key = ""

    def __init__(self, env, p, servers):
        self.env, self.p, self.servers = env, p, servers
        self.res = simpy.Resource(env, capacity=servers)
        self.busy_time = self.wait_sum = 0.0
        self.served = 0

    def mean_service(self, req, stage):
        raise NotImplementedError

    def serve(self, req, rng, stage=0):
        start = self.env.now
        with self.res.request() as slot:
            yield slot
            begin = self.env.now
            duration = rng.expovariate(1.0 / self.mean_service(req, stage))
            yield self.env.timeout(duration)
        lo, hi = self.p.warmup * 1000, self.p.horizon * 1000
        self.busy_time += max(0.0, min(self.env.now, hi) - max(begin, lo))
        if req.arrival >= lo:
            self.wait_sum += begin - start
            self.served += 1

    def utilization(self):
        window = (self.p.horizon - self.p.warmup) * 1000
        return self.busy_time / (window * self.servers)


class AppServer(Resource):
    key = "app"

    def mean_service(self, req, stage):
        p = self.p
        if stage == 0:                   # разбор запроса
            return p.t_parse
        moved = 0.0 if p.busy_db else req.logic_ms
        return p.t_post + p.g * req.rows_fetched + moved


class DbCpu(Resource):
    key = "db"

    def mean_service(self, req, stage):
        p = self.p
        if p.verify:
            return p.verify_service
        logic = req.logic_ms if p.busy_db else 0.0     # АП-1
        return p.t0 + p.a * req.rows_fetched + logic


class DbDisk(Resource):
    key = "disk"

    def mean_service(self, req, stage):
        return self.p.t_io + self.p.b * req.rows_fetched      # АП-2


class NetworkLink(Resource):
    key = "net"

    def mean_service(self, req, stage):
        p = self.p                                             # АП-2
        return p.t_net + req.volume_kb(p.row_kb) / p.bandwidth


class ConnectionPool:
    def __init__(self, env, size):
        self.res = simpy.Resource(env, capacity=size)
        self.size, self.peak = size, 0

    @property
    def in_use(self):
        return self.res.count

    def acquire(self):
        return self.res.request()


class Statistics:
    def __init__(self):
        self.resp, self.types, self.done_at = [], [], []
        self.pool_wait, self.hold, self.volume = [], [], []

    def collect(self, req, now, pool_wait, hold, row_kb):
        self.resp.append(now - req.arrival)
        self.types.append(req.type)
        self.done_at.append(now / 1000)
        self.pool_wait.append(pool_wait)
        self.hold.append(hold)
        self.volume.append(req.volume_kb(row_kb))


def percentile(values, q):
    s = sorted(values)
    if not s:
        return float("nan")
    pos = (len(s) - 1) * q
    i = int(pos)
    j = min(i + 1, len(s) - 1)
    return s[i] + (s[j] - s[i]) * (pos - i)


class Simulator:
    """Управляет модельным временем (мс), генератором запросов и ресурсами."""

    def __init__(self, p, log_limit=0, trace_step=0.0, trace_until=60.0):
        self.p = p
        self.env = simpy.Environment()
        self.rng = random.Random(p.seed)
        self.scenario = Scenario(p)
        self.stats = Statistics()
        self.pool = ConnectionPool(self.env, p.pool)
        self.app = AppServer(self.env, p, p.c_app)
        self.db = DbCpu(self.env, p, p.c_db)
        self.disk = DbDisk(self.env, p, p.c_disk)
        self.net = NetworkLink(self.env, p, p.c_net)
        self.log, self.log_limit = [], log_limit
        self.trace, self.trace_step = [], trace_step
        self.trace_until = trace_until

    def note(self, req, text):
        if len(self.log) < self.log_limit:
            self.log.append(f"{self.env.now / 1000:9.3f} с  запрос {req.id:>4} "
                            f"T{req.type + 1}: {text}")

    def generator(self):
        p, rid = self.p, 0
        while True:
            yield self.env.timeout(self.rng.expovariate(p.lam / 1000.0))
            if self.env.now >= p.horizon * 1000:
                return
            rid += 1
            k = self.rng.choices((0, 1, 2), weights=p.mix)[0]
            req = self.scenario.apply(rid, k, self.env.now)
            self.env.process(self.handle(req))

    def handle(self, req):
        """Маршрут запроса по станциям сети."""
        env, p, rng = self.env, self.p, self.rng
        self.note(req, "поступил")
        if p.verify:
            yield from self.db.serve(req, rng)
            self.finish(req, 0.0, 0.0)
            return
        yield from self.app.serve(req, rng, 0)
        asked = env.now
        with self.pool.acquire() as conn:
            yield conn
            got = env.now
            self.pool.peak = max(self.pool.peak, self.pool.in_use)
            self.note(req, f"получил соединение ({self.pool.in_use}/{p.pool})")
            yield from self.db.serve(req, rng)
            self.note(req, "SQL выполнен")
            yield from self.disk.serve(req, rng)
            yield from self.net.serve(req, rng)
            self.note(req, f"передано {req.volume_kb(p.row_kb):.0f} КБ")
            yield from self.app.serve(req, rng, 1)
            held = env.now - got
        self.finish(req, got - asked, held)

    def finish(self, req, pool_wait, held):
        self.note(req, f"ответ через {self.env.now - req.arrival:.1f} мс")
        if req.arrival >= self.p.warmup * 1000:
            self.stats.collect(req, self.env.now, pool_wait, held,
                               self.p.row_kb)

    def sampler(self):
        limit = min(self.trace_until, self.p.horizon) * 1000
        while self.env.now < limit:
            row = [self.env.now / 1000, self.pool.in_use]
            for key in STATIONS:
                res = getattr(self, key).res
                row += [res.count, len(res.queue)]
            self.trace.append(row)
            yield self.env.timeout(self.trace_step)

    def run(self):
        self.env.process(self.generator())
        if self.trace_step:
            self.env.process(self.sampler())
        self.env.run()                       # после горизонта сеть опустошается
        return self.results()

    def results(self):
        p, s = self.p, self.stats
        n = len(s.resp)
        window = p.horizon - p.warmup
        out = {"n": n, "T": sum(s.resp) / n, "T95": percentile(s.resp, 0.95),
               "X": sum(1 for t in s.done_at if t <= p.horizon) / window,
               "V": sum(s.volume) / n,
               "pool_mean": sum(s.hold) / (window * 1000),
               "pool_peak": self.pool.peak,
               "pool_wait": sum(s.pool_wait) / n}
        for k in range(3):
            part = [t for t, c in zip(s.resp, s.types) if c == k]
            out[f"T_{k + 1}"] = sum(part) / len(part) if part else float("nan")
        for key in STATIONS:
            st = getattr(self, key)
            out["rho_" + key] = st.utilization()
            out["W_" + key] = st.wait_sum / max(st.served, 1)
        return out


def run_once(p):
    return Simulator(p).run()
