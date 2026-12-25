"""Графический интерфейс программы AntipatternSim (Qt for Python)."""
from dataclasses import replace

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox,
                               QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                               QMainWindow, QPlainTextEdit, QPushButton,
                               QSlider, QSpinBox, QTableWidget,
                               QTableWidgetItem, QTabWidget, QVBoxLayout,
                               QWidget)

from . import experiments as ex
from .analytic import solve
from .model import SCENARIO_NAMES, STATION_NAMES, STATIONS, Params, Simulator

matplotlib.rcParams.update({"font.size": 9, "axes.titlesize": 9})
METRICS = (("T", "Среднее время отклика, мс"), ("T95", "95-й процентиль, мс"),
           ("X", "Пропускная способность, запр./с"),
           ("rho_app", "Загрузка CPU приложения"),
           ("rho_db", "Загрузка CPU СУБД"), ("rho_disk", "Загрузка диска"),
           ("rho_net", "Загрузка сети"), ("V", "Объём данных на запрос, КБ"),
           ("pool_mean", "Среднее число занятых соединений"),
           ("pool_peak", "Пик занятых соединений"),
           ("pool_wait", "Ожидание соединения, мс"))


class Worker(QThread):
    progress = Signal(int, int)
    done = Signal(object)

    def __init__(self, job):
        super().__init__()
        self.job = job

    def run(self):
        self.done.emit(self.job(self.progress.emit))


class Canvas(FigureCanvasQTAgg):
    def __init__(self):
        super().__init__(Figure(figsize=(8, 5), layout="constrained"))


def simulate(p):
    sim = Simulator(p, log_limit=600, trace_step=50.0, trace_until=30.0)
    return sim, sim.run()


class SchemeView(QWidget):
    """Анимация: очереди и занятость приборов на станциях."""

    def __init__(self):
        super().__init__()
        self.sim, self.index = None, 0
        self.setMinimumHeight(430)

    def show_state(self, sim, index):
        self.sim, self.index = sim, index
        self.update()

    def paintEvent(self, _):
        g = QPainter(self)
        g.setRenderHint(QPainter.Antialiasing)
        g.fillRect(self.rect(), QColor("white"))
        g.setFont(QFont("Segoe UI", 10))
        if not self.sim:
            g.drawText(self.rect(), Qt.AlignCenter, "Выполните прогон")
            return
        row = self.sim.trace[self.index]
        width = self.width() / 4
        g.setPen(QColor("black"))
        g.drawText(20, 30, f"Модельное время: {row[0]:.2f} с     Занято "
                   f"соединений пула: {row[1]} из {self.sim.pool.size}")
        g.drawRect(QRectF(20, 42, self.width() - 40, 18))
        share = row[1] / self.sim.pool.size
        g.fillRect(QRectF(21, 43, (self.width() - 42) * share, 16),
                   QColor("#e67e22" if share < 0.8 else "#c0392b"))
        for i, key in enumerate(STATIONS):
            busy, queue = row[2 + 2 * i], row[3 + 2 * i]
            station = getattr(self.sim, key)
            x = i * width + 20
            g.setPen(QPen(QColor("#2c3e50"), 1.5))
            g.drawText(QRectF(x, 85, width - 40, 25), Qt.AlignCenter,
                       STATION_NAMES[key])
            for n in range(station.servers):
                g.setBrush(QColor("#27ae60" if n < busy else "#ecf0f1"))
                g.drawEllipse(QRectF(x + n * 34, 120, 28, 28))
            g.setBrush(QColor("#3498db"))
            g.setPen(Qt.NoPen)
            for n in range(min(queue, 60)):
                g.drawRect(QRectF(x + (n % 10) * 17, 170 + (n // 10) * 22,
                                  13, 17))
            g.setPen(QColor("black"))
            g.drawText(int(x), 330, f"в очереди: {queue}")
            g.drawText(int(x), 350, f"занято: {busy} из {station.servers}")
        g.drawText(20, 395, "Зелёный круг – занятый прибор, синий прямоугольник"
                   " – запрос в очереди (показано не более 60).")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AntipatternSim – модель антипаттернов Busy "
                            "Database и Extraneous Fetching")
        self.resize(1280, 800)
        self.sim = self.worker = None
        self.tabs = QTabWidget()
        self.tabs.addTab(self.model_tab(), "Модель")
        self.tabs.addTab(self.animation_tab(), "Анимация")
        self.tabs.addTab(self.plots_tab(), "Графики прогона")
        self.tabs.addTab(self.experiments_tab(), "Эксперименты")
        self.setCentralWidget(self.tabs)

    def spin(self, form, title, value, low, high, step=1):
        box = QDoubleSpinBox() if isinstance(value, float) else QSpinBox()
        box.setRange(low, high)
        box.setSingleStep(step)
        box.setValue(value)
        form.addRow(title, box)
        return box

    def model_tab(self):
        page, p = QWidget(), Params()
        left, layout = QWidget(), QHBoxLayout(page)
        side = QVBoxLayout(left)
        group = QGroupBox("Параметры")
        form = QFormLayout(group)
        self.f = {
            "lam": self.spin(form, "Интенсивность λ, запр./с", p.lam, 1., 100.),
            "c_app": self.spin(form, "Ядер приложения", p.c_app, 1, 64),
            "c_db": self.spin(form, "Ядер СУБД", p.c_db, 1, 64),
            "pool": self.spin(form, "Размер пула соединений", p.pool, 1, 500),
            "horizon": self.spin(form, "Длительность прогона, с",
                                 p.horizon, 70., 5000., 100),
            "seed": self.spin(form, "Зерно ГСЧ", p.seed, 1, 99999)}
        self.busy = QCheckBox("АП-1: бизнес-логика в СУБД")
        self.extra = QCheckBox("АП-2: избыточная выборка")
        self.busy.setChecked(True)
        self.extra.setChecked(True)
        form.addRow(self.busy)
        form.addRow(self.extra)
        self.run_button = QPushButton("Запустить прогон")
        self.run_button.clicked.connect(self.run_model)
        form.addRow(self.run_button)
        side.addWidget(group)
        self.metrics = QTableWidget(len(METRICS), 3)
        self.metrics.setHorizontalHeaderLabels(["Показатель", "Имитация",
                                                "Аналитика"])
        self.metrics.verticalHeader().hide()
        self.metrics.setColumnWidth(0, 230)
        side.addWidget(self.metrics)
        left.setFixedWidth(470)
        layout.addWidget(left)
        box = QGroupBox("Журнал событий (начало прогона)")
        inner = QVBoxLayout(box)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QFont("Consolas", 9))
        inner.addWidget(self.log)
        layout.addWidget(box)
        return page

    def params(self):
        values = {name: box.value() for name, box in self.f.items()}
        return Params(busy_db=self.busy.isChecked(),
                      extraneous=self.extra.isChecked(), **values)

    def run_model(self):
        p = self.params()
        self.run_button.setEnabled(False)
        self.worker = Worker(lambda _: simulate(p))
        self.worker.done.connect(self.model_done)
        self.worker.start()

    def model_done(self, result):
        self.sim, res = result
        theory = solve(self.sim.p)
        for row, (key, title) in enumerate(METRICS):
            digits = 3 if key.startswith("rho") else 1
            cells = [title, f"{res[key]:.{digits}f}",
                     f"{theory[key]:.{digits}f}" if key in theory else "–"]
            for col, text in enumerate(cells):
                self.metrics.setItem(row, col, QTableWidgetItem(text))
        self.log.setPlainText("\n".join(self.sim.log))
        self.slider.setRange(0, len(self.sim.trace) - 1)
        self.slider.setValue(len(self.sim.trace) // 2)
        self.view.show_state(self.sim, self.slider.value())
        self.draw_plots()
        self.run_button.setEnabled(True)

    def animation_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self.view = SchemeView()
        layout.addWidget(self.view, 1)
        bar = QHBoxLayout()
        self.play = QPushButton("▶ Пуск")
        self.play.clicked.connect(self.toggle)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(
            lambda i: self.sim and self.view.show_state(self.sim, i))
        bar.addWidget(self.play)
        bar.addWidget(self.slider)
        layout.addLayout(bar)
        self.timer = QTimer(self)
        self.timer.timeout.connect(
            lambda: self.slider.setValue((self.slider.value() + 1)
                                         % (self.slider.maximum() + 1)))
        return page

    def toggle(self):
        if self.timer.isActive():
            self.timer.stop()
            self.play.setText("▶ Пуск")
        else:
            self.timer.start(50)
            self.play.setText("❚❚ Пауза")

    def plots_tab(self):
        self.plots = Canvas()
        return self.plots

    def draw_plots(self):
        fig, s = self.plots.figure, self.sim.stats
        fig.clear()
        ax = fig.subplots(2, 2)
        ax[0, 0].plot(s.done_at, s.resp, ".", ms=1)
        ax[0, 0].set(title="Время отклика запросов", xlabel="время, с",
                     ylabel="мс")
        ax[0, 1].hist(s.resp, bins=60, color="#7e57c2")
        ax[0, 1].set(title="Распределение времени отклика", xlabel="мс")
        rho = [getattr(self.sim, k).utilization() for k in STATIONS]
        ax[1, 0].barh([STATION_NAMES[k] for k in STATIONS], rho,
                      color="#43a047")
        ax[1, 0].set(title="Загрузка ресурсов", xlim=(0, 1))
        ax[1, 0].invert_yaxis()
        ax[1, 1].plot([r[0] for r in self.sim.trace],
                      [r[1] for r in self.sim.trace], color="#e67e22")
        ax[1, 1].set(title="Занятые соединения (первые 30 с)",
                     xlabel="время, с")
        self.plots.draw()

    def experiments_tab(self):
        page = QWidget()
        layout = QHBoxLayout(page)
        left = QWidget()
        side = QVBoxLayout(left)
        self.kind = QComboBox()
        self.kind.addItems(["Э0. Верификация по формуле Эрланга C",
                            "Э1. Влияние сочетания антипаттернов",
                            "Э2. Факторы АП-1 × АП-2, отклик T95",
                            "Э3. Ядра СУБД × рефакторинг"])
        self.reps = QSpinBox()
        self.reps.setRange(5, 100)
        self.reps.setValue(10)
        start = QPushButton("Выполнить")
        start.clicked.connect(self.run_experiment)
        self.start_button = start
        self.status = QLabel()
        self.report = QPlainTextEdit()
        self.report.setFont(QFont("Consolas", 8))
        self.report.setLineWrapMode(QPlainTextEdit.NoWrap)
        for item in (self.kind, QLabel("Реплик на уровень"), self.reps, start,
                     self.status, self.report):
            side.addWidget(item)
        left.setFixedWidth(520)
        layout.addWidget(left)
        self.chart = Canvas()
        layout.addWidget(self.chart)
        return page

    def run_experiment(self):
        kind, n = self.kind.currentIndex(), self.reps.value()
        jobs = [ex.verification, ex.experiment1, ex.experiment2,
                ex.experiment3]
        self.start_button.setEnabled(False)
        self.worker = Worker(lambda cb: (kind, jobs[kind](n, progress=cb)))
        self.worker.progress.connect(
            lambda i, m: self.status.setText(f"Прогон {i} из {m}"))
        self.worker.done.connect(self.experiment_done)
        self.worker.start()

    def experiment_done(self, result):
        kind, out = result
        fig = self.chart.figure
        fig.clear()
        ax = fig.subplots()
        lines = []
        if kind == 0:
            for r in out:
                lines.append(f"λ={r['lam']}  ρ={r['rho']:.3f}  Wq теор="
                             f"{r['wq_t']:.2f}  модель={r['wq_m']:.2f} мс "
                             f"[{r['lo']:.2f}; {r['hi']:.2f}]")
            x = [r["rho"] for r in out]
            ax.plot(x, [r["wq_t"] for r in out], "-", label="формула Эрланга C")
            ax.errorbar(x, [r["wq_m"] for r in out], fmt="o", capsize=4,
                        yerr=[r["hi"] - r["wq_m"] for r in out],
                        label="модель, 95 % ДИ")
            ax.set(xlabel="загрузка ρ", ylabel="Wq, мс")
            ax.legend()
        elif kind == 1:
            st = out["stat"]
            for name, d in st["describe"].items():
                lines.append(f"{name} ({SCENARIO_NAMES[name]}): {d['mean']:.1f}"
                             f" ± {d['half']:.1f} мс, p норм.="
                             f"{d['p_norm']:.3f}")
            lines += [f"\nF={st['F']:.1f}  p={st['p']:.3g}  "
                      f"eta2={st['eta2']:.3f}",
                      f"Левене p={st['levene'].pvalue:.3g}",
                      f"Уэлч F={st['welch'][0]:.1f} p={st['welch'][1]:.3g}",
                      f"Краскел–Уоллис H={st['kruskal'].statistic:.1f} "
                      f"p={st['kruskal'].pvalue:.3g}", "", st["tukey"]]
            ax.boxplot(list(out["groups"].values()),
                       tick_labels=list(out["groups"]))
            ax.set(ylabel="среднее время отклика, мс")
        else:
            lines.append(out["table"].to_string(float_format="%.4g"))
            lines.append("\nСредние значения, мс:\n"
                         + out["means"].to_string(float_format="%.1f"))
            means = out["means"]["mean"].unstack(0)
            for column in means:
                name = column if kind == 3 else f"busyDb={column}"
                ax.plot(means.index.astype(str), means[column], "o-",
                        label=name)
            ax.set(yscale="log", ylabel="отклик, мс", xlabel=(
                "ядер СУБД" if kind == 3 else "extraneousFetch"))
            ax.legend()
        self.report.setPlainText("\n".join(lines))
        self.chart.draw()
        self.start_button.setEnabled(True)
