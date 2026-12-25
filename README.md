# AntipatternSim

Имитационная модель антипаттернов чрезмерно нагруженной базы данных (Busy Database)
и избыточной выборки данных (Extraneous Fetching). Курсовая работа по дисциплине
«Имитационное моделирование дискретных процессов».

## Запуск (Windows, Python 3.12)

```powershell
python -m venv venv
venv\Scripts\pip install -r requirements.txt
venv\Scripts\python main.py
```

## Состав

- `apsim/model.py` — дискретно-событийная модель (SimPy)
- `apsim/analytic.py` — приближённый аналитический расчёт
- `apsim/experiments.py` — серии прогонов и статистическая обработка
- `apsim/gui.py` — графический интерфейс (PySide6)
- `sqlite_test.py` — замер зависимости времени выборки от числа строк
