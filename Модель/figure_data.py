"""Выгружает числовые точки рисунков 3–5 из результатов полной серии."""

import argparse
import csv
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from run import save_csv

REPETITIONS = 30
T_95_DF29 = 2.04523


def read_rows(directory, name):
    with (directory / name).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def get_points(directory):
    repeats = range(1, REPETITIONS + 1)

    # Рисунок 3. Ответы в срок при четырёхкратной нагрузке.
    load = {
        row["config"]: row for row in read_rows(directory, "summary.csv")
        if row["scenario"] == "load_4"
    }
    for config in ("A", "B", "C", "D"):
        row = load[config]
        if int(row["repetitions"]) != REPETITIONS:
            raise ValueError(f"В load_4 для {config} требуется {REPETITIONS} повторений")
        yield 3, config, "load_4", "p_ok_pct", 100 * float(row["p_ok"])
        yield 3, config, "load_4", "p_min_pct", 100 * float(row["p_min"])

    # Рисунок 4. Потери за окно всплеска при FIFO и RR в раздельных пулах.
    windows = {
        (row["scenario"], row["config"], int(row["tenant"]), int(row["rep"])): float(row["p_ok"])
        for row in read_rows(directory, "requests.csv")
        if row["scenario"] in ("load_1", "burst") and row["period"] == "window"
        and row["config"] in ("C", "D")
    }
    for config in ("C", "D"):
        for tenant in range(1, 5):
            losses = [
                windows["load_1", config, tenant, repeat] - windows["burst", config, tenant, repeat]
                for repeat in repeats
            ]
            yield 4, config, tenant, "loss_pp", 100 * mean(losses)

    # Рисунок 5. Прирост времени публикации при пакете обучений и его 95%-й ДИ.
    training_times = {
        (row["scenario"], row["config"], int(row["rep"])): float(row["train_mean_s"])
        for row in read_rows(directory, "resources.csv")
        if row["scenario"] in ("load_1", "batch") and row["config"] in ("A", "C")
    }
    for config in ("A", "C"):
        increases = [
            training_times["batch", config, repeat] - training_times["load_1", config, repeat]
            for repeat in repeats
        ]
        increase = mean(increases)
        half_width = T_95_DF29 * stdev(increases) / sqrt(REPETITIONS)
        comparison = "batch_minus_load_1"
        yield 5, config, comparison, "increase_s", increase
        yield 5, config, comparison, "ci_low_s", increase - half_width
        yield 5, config, comparison, "ci_high_s", increase + half_width


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parents[1] / "Результаты"
    parser.add_argument("--results", type=Path, default=default, help="каталог с CSV полной серии")
    args = parser.parse_args()
    try:
        points = list(get_points(args.results))
    except (OSError, KeyError, ValueError) as error:
        parser.error(f"Нужны CSV полной серии из {REPETITIONS} повторений: {error}")
    path = args.results / "figure_data.csv"
    save_csv(path, ("figure", "config", "x", "metric", "value"), points)
    print(path)


if __name__ == "__main__":
    main()
