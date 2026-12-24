"""Контрольные проверки, запуск серий и сохранение результатов в CSV."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from model import A, B, ARRIVE_I, ARRIVE_T, SCENARIOS, SECOND, Config, Simulation, make_trace

REQUEST_HEADER = (
    "scenario", "rep", "seed", "config", "period", "tenant", "input", "ok",
    "timeout", "overflow", "unauthorized", "p_ok", "mean_s", "p95_s", "stale_share",
)
RESOURCE_HEADER = (
    "scenario", "rep", "seed", "config", "slot_seconds_i", "slot_seconds_t", "util_total",
    "util_i_or_i_share", "util_t_dedicated", "mean_q_i", "mean_q_t", "max_q_i", "max_q_t",
    "train_input", "train_ok", "train_rejected", "train_overflow", "train_unfinished", "train_mean_s",
)
SUMMARY_HEADER = (
    "scenario", "config", "repetitions", "p_min", "p_ok", "train_mean_s", "util_total", "p_min_window",
)


def run_checks():
    s = SECOND
    arrivals = sorted([
        (700 * s, ARRIVE_I, 0, 0, 1_960_000, 0),
        (700 * s, ARRIVE_I, 1, 1, 3 * s, 1),
        (700 * s, ARRIVE_I, 2, 2, s, 1),
        (700 * s, ARRIVE_I, 8, 2, s, 2),
        (701 * s, ARRIVE_I, 3, 3, 200_000, 3),
        (800 * s, ARRIVE_T, 4, 0, s, 0.99),
        (800 * s, ARRIVE_T, 5, 0, s, 0),
        (800 * s, ARRIVE_T, 6, 0, s, 0),
    ])
    _, _, journal = Simulation(Config("check", 2, 1), with_journal=True).run(arrivals)
    expected = {
        (702, "inference_ok", 0), (702, "timeout_running", 1),
        (700, "unauthorized", 2), (702.2, "inference_ok", 3),
        (702, "timeout_waiting", 8), (811, "rejected", 4),
        (822, "published", 5), (800, "training_overflow", 6),
    }
    observed = {tuple(row[:3]) for row in journal}
    if not expected <= observed:
        raise RuntimeError(f"В контрольной трассе отсутствуют события: {expected - observed}")

    crowded = [(700 * s, ARRIVE_I, i, 0, 200_000, 0) for i in range(202)]
    requests, _, _ = Simulation(A).run(crowded)
    _, empty_resources, _ = Simulation(A).run([])
    if requests[0][5] != 2 or empty_resources[0] != 0:
        raise RuntimeError("Ошибка проверки переполнения или пустой трассы")

    version_trace = [
        (700 * s, ARRIVE_T, 0, 0, s, 0),
        (710 * s, ARRIVE_I, 1, 0, 1_500_000, 0),
        (711 * s, ARRIVE_I, 2, 0, 200_000, 0),
    ]
    _, _, version_journal = Simulation(A, with_journal=True).run(version_trace)
    versions = {row[2]: row[4] for row in version_journal if row[1] == "inference_ok"}
    if versions != {1: 0, 2: 1}:
        raise RuntimeError("Версия запроса должна фиксироваться при запуске")

    one_tenant = [event for event in arrivals if event[3] == 0]
    if Simulation(A).run(one_tenant) != Simulation(B).run(one_tenant):
        raise RuntimeError("FIFO и RR различаются для одного арендатора")
    if Simulation(A).run(arrivals) != Simulation(A).run(arrivals):
        raise RuntimeError("Трасса не воспроизводится")
    return journal


def run_indicators(requests, resources):
    """Показатели одного прогона для последующего усреднения."""
    main = [row for row in requests if row[0] == "all"]
    window = [row for row in requests if row[0] == "window"]
    p_min = min(row[7] for row in main if row[7] is not None)
    p_min_window = min(row[7] for row in window if row[7] is not None)
    p_ok = sum(row[3] for row in main) / sum(row[2] for row in main)
    return p_min, p_ok, resources[-1], resources[2], p_min_window


def save_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def run_experiments(scenarios, repetitions, output, journal):
    requests, resources = [], []
    indicators = defaultdict(list)

    for scenario in scenarios:
        for repeat in range(1, repetitions + 1):
            seed = 221206 + 104729 * repeat
            trace = make_trace(scenario, seed)
            for config in scenario.configs:
                by_tenant, by_resource, _ = Simulation(config, scenario.acceptance).run(trace)
                prefix = [scenario.name, repeat, seed, config.name]
                requests.extend([*prefix, *row] for row in by_tenant)
                resources.append([*prefix, *by_resource])
                indicators[scenario.name, config.name].append(run_indicators(by_tenant, by_resource))
        print(f"Готово: {scenario.name}", flush=True)

    summary = []
    for (scenario, config), records in indicators.items():
        averages = []
        for column in zip(*records):
            values = [value for value in column if value is not None]
            averages.append(mean(values) if values else None)
        summary.append([scenario, config, len(records), *averages])

    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "requests.csv", REQUEST_HEADER, requests)
    save_csv(output / "resources.csv", RESOURCE_HEADER, resources)
    save_csv(output / "summary.csv", SUMMARY_HEADER, summary)
    save_csv(output / "control.csv", ("time_s", "event", "id", "tenant", "detail"), journal)
    print(f"Завершено прогонов: {len(resources)}. Результаты: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="выполнить только контрольные проверки")
    parser.add_argument("--scenario", choices=[scenario.name for scenario in SCENARIOS])
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--output", type=Path, help="каталог для результатов")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats должно быть положительным числом")

    journal = run_checks()
    print("Контрольные проверки пройдены.")
    if args.check:
        return
    scenarios = [s for s in SCENARIOS if args.scenario is None or s.name == args.scenario]
    output = args.output
    if output is None:
        root = Path(__file__).resolve().parents[1]
        folder = "Результаты" if args.scenario is None and args.repeats == 30 else "Пробный_прогон"
        output = root / folder
    run_experiments(scenarios, args.repeats, output, journal)


if __name__ == "__main__":
    main()
