"""Дискретно-событийная модель общего сервиса для четырёх арендаторов."""

from collections import deque
from dataclasses import dataclass, field
from heapq import heappop, heappush
from math import ceil, cos, exp, log, log1p, sqrt, tau

SECOND = 1_000_000  # модельное время в целых микросекундах
HORIZON = 7200 * SECOND
WARM_UP = 600 * SECOND
DEADLINE = 2 * SECOND
API_DELAY = 40_000
VALIDATION_TIME = 10 * SECOND
STALE_AGE = 1800 * SECOND
WINDOW_START, WINDOW_END = 1800 * SECOND, 2400 * SECOND
RATES = (4, 3, 2, 1)
INFERENCE, TRAINING = 0, 1

# Порядок при равном времени: завершение точно в срок считается успехом.
FINISH_I, FINISH_T, VALIDATE, TIMEOUT, ARRIVE_I, ARRIVE_T, READY = range(7)


@dataclass(frozen=True)
class Config:
    name: str
    inference_slots: int
    training_slots: int  # 0 означает общий пул
    round_robin: bool = False


A = Config("A", 8, 0)
B = Config("B", 8, 0, True)
C = Config("C", 6, 2)
D = Config("D", 6, 2, True)
STANDARD = (A, B, C, D)
SPLITS = (Config("C71", 7, 1), Config("D71", 7, 1, True), C, D,
          Config("C53", 5, 3), Config("D53", 5, 3, True))


@dataclass(frozen=True)
class Scenario:
    name: str
    load: float = 1
    burst: bool = False
    batch: bool = False
    training_mean: int = 120
    acceptance: float = 0.95
    training_enabled: bool = True
    configs: tuple = STANDARD


SCENARIOS = (
    *(Scenario(f"load_{load}", load=load) for load in (0.5, 1, 2, 4, 6)),
    Scenario("burst", burst=True),
    Scenario("batch", batch=True),
    Scenario("split", configs=SPLITS),
    Scenario("train_60", training_mean=60),
    Scenario("train_240", training_mean=240),
    Scenario("accept_80", acceptance=0.8),
    Scenario("accept_100", acceptance=1),
    Scenario("analytic", training_enabled=False, configs=(A,)),
)


def compatible_random(seed):
    """Тот же генератор Mulberry32, что в исходной JavaScript-модели."""
    mask = 0xFFFFFFFF

    def draw():
        nonlocal seed
        seed = (seed + 0x6D2B79F5) & mask
        value = ((seed ^ (seed >> 15)) * (1 | seed)) & mask
        product = ((value ^ (value >> 7)) * (61 | value)) & mask
        value ^= (value + product) & mask
        return (value ^ (value >> 14)) / (mask + 1)

    return draw


def sample_duration(draw, mean, cv):
    """Логнормальная длительность со средним mean и вариацией cv."""
    variance = log1p(cv * cv)
    normal = sqrt(-2 * log(1 - draw())) * cos(tau * draw())
    duration = SECOND * mean * exp(sqrt(variance) * normal - variance / 2)
    return max(1, int(duration + 0.5))


def make_trace(scenario, seed):
    """Готовит одну трассу поступлений для всех сравниваемых конфигураций."""
    events = []

    def add_poisson_flow(tenant, start, end, rate, draw):
        time = start
        while True:
            interval = -log(1 - draw()) * SECOND / rate
            time += max(1, int(interval + 0.5))
            if time >= end:
                return
            duration = sample_duration(draw, 0.20, 0.5)
            events.append((time, ARRIVE_I, len(events), tenant, duration, tenant))

    for tenant, rate in enumerate(RATES):
        draw = compatible_random(seed + 317 * tenant)
        add_poisson_flow(tenant, 0, HORIZON, rate * scenario.load, draw)
    if scenario.burst:
        draw = compatible_random(seed + 925731)
        add_poisson_flow(0, WINDOW_START, WINDOW_END, 20 * scenario.load, draw)

    if scenario.training_enabled:
        draw = compatible_random(seed + 28001)
        extra = compatible_random(seed + 38001)
        for tenant in range(len(RATES)):
            start = (900 + 225 * tenant) * SECOND
            for time in range(start, HORIZON, 900 * SECOND):
                duration = sample_duration(draw, scenario.training_mean, 0.3)
                events.append((time, ARRIVE_T, len(events), tenant, duration, draw()))
            if scenario.batch:
                duration = sample_duration(extra, scenario.training_mean, 0.3)
                events.append((WINDOW_START, ARRIVE_T, len(events), tenant, duration, extra()))
    return sorted(events)


@dataclass(slots=True)
class Counts:
    received: int = 0
    late: int = 0
    overflow: int = 0
    unauthorized: int = 0
    stale: int = 0
    delays: list = field(default_factory=list)

    def row(self):
        self.delays.sort()
        ok = len(self.delays)
        if ok + self.late + self.overflow + self.unauthorized != self.received:
            raise RuntimeError("Нарушен баланс исходов запросов")
        return [
            self.received, ok, self.late, self.overflow, self.unauthorized,
            ok / self.received if self.received else None,
            sum(self.delays) / ok if ok else None,
            self.delays[ceil(0.95 * ok) - 1] if ok else None,
            self.stale / ok if ok else None,
        ]


@dataclass(slots=True)
class Job:
    id: int
    tenant: int
    duration: int
    ready: int
    training: bool = False
    validation: float = 0
    arrival: int = 0
    phase: str = "api"
    counts: tuple = ()
    version: int = 0
    stamp: int = 0


@dataclass(slots=True)
class Tenant:
    # Словарь сохраняет порядок вставки и позволяет удалить просроченный запрос по ID.
    inference_queue: dict = field(default_factory=dict)
    training_queue: deque = field(default_factory=deque)
    training_active: bool = False
    version: int = 0
    stamp: int = 0
    all_requests: Counts = field(default_factory=Counts)
    window_requests: Counts = field(default_factory=Counts)


def queue_order(job):
    return job.ready, job.id


class Simulation:
    """Состояние и правила одного прогона модели."""

    def __init__(self, config, acceptance=0.95, with_journal=False):
        self.config = config
        self.acceptance = acceptance
        self.tenants = [Tenant() for _ in RATES]
        self.calendar = []
        self.now = 0
        self.busy = [0, 0]
        self.queued = [0, 0]
        self.busy_area = [0, 0]
        self.queue_area = [0, 0]
        self.max_queue = [0, 0]
        self.turn = [0, 0]
        self.training_input = 0
        self.training_accepted = 0
        self.training_rejected = 0
        self.training_overflow = 0
        self.training_elapsed = 0
        self.with_journal = with_journal
        self.journal = []

    def schedule(self, time, kind, job):
        heappush(self.calendar, (time, kind, job.id, job.tenant, job, None))

    def log(self, kind, job_id, tenant, detail=""):
        if self.with_journal:
            self.journal.append([self.now / SECOND, kind, job_id, tenant + 1, detail])

    def account_time(self, next_time):
        """Учитывает занятость и длину очередей между соседними событиями."""
        span = min(HORIZON, next_time) - max(self.now, WARM_UP)
        if span > 0:
            for pool in (INFERENCE, TRAINING):
                self.busy_area[pool] += self.busy[pool] * span
                self.queue_area[pool] += self.queued[pool] * span
                self.max_queue[pool] = max(self.max_queue[pool], self.queued[pool])

    def first_job(self, pool, tenant):
        inference = None
        training = None
        if pool == INFERENCE:
            inference = next(iter(tenant.inference_queue.values()), None)
        if pool == TRAINING or self.config.training_slots == 0:
            if tenant.training_queue and not tenant.training_active:
                training = tenant.training_queue[0]
        if inference is None:
            return training
        if training is None:
            return inference
        return min(inference, training, key=queue_order)

    def choose_job(self, pool):
        chosen = None
        for offset in range(len(self.tenants)):
            index = (self.turn[pool] + offset) % len(self.tenants)
            job = self.first_job(pool, self.tenants[index])
            if job is None:
                continue
            if self.config.round_robin:
                self.turn[pool] = (index + 1) % len(self.tenants)
                return job
            if chosen is None or queue_order(job) < queue_order(chosen):
                chosen = job
        return chosen

    def dispatch(self, pool):
        """Назначает задания свободным слотам после обработки событий момента."""
        shared = self.config.training_slots == 0
        capacity = (self.config.inference_slots, self.config.training_slots)[pool]
        free = capacity - (sum(self.busy) if shared else self.busy[pool])
        for _ in range(free):
            if (sum(self.queued) if shared else self.queued[pool]) == 0:
                break
            job = self.choose_job(pool)
            if job is None:
                break
            tenant = self.tenants[job.tenant]
            if job.training:
                tenant.training_queue.popleft()
                tenant.training_active = True
                self.queued[TRAINING] -= 1
                self.busy[TRAINING] += 1
                self.schedule(self.now + job.duration, FINISH_T, job)
                self.log("start_training", job.id, job.tenant)
            else:
                del tenant.inference_queue[job.id]
                self.queued[INFERENCE] -= 1
                self.busy[INFERENCE] += 1
                job.phase = "running"
                job.stamp, job.version = tenant.stamp, tenant.version
                self.schedule(self.now + job.duration, FINISH_I, job)
                self.log("start_inference", job.id, job.tenant, job.version)

    def receive_request(self, tenant, job_id, index, duration, context):
        counts = []
        if self.now >= WARM_UP:
            counts.append(tenant.all_requests)
        if WINDOW_START <= self.now < WINDOW_END:
            counts.append(tenant.window_requests)
        for counter in counts:
            counter.received += 1
        if context != index:
            for counter in counts:
                counter.unauthorized += 1
            self.log("unauthorized", job_id, index)
            return
        ready = self.now + API_DELAY
        job = Job(job_id, index, duration, ready, arrival=self.now, counts=tuple(counts))
        self.schedule(ready, READY, job)
        self.schedule(self.now + DEADLINE, TIMEOUT, job)

    def handle(self, event):
        """Меняет состояние в зависимости от типа очередного события."""
        _, kind, job_id, index, data, extra = event
        tenant = self.tenants[index]

        if kind == ARRIVE_I:
            self.receive_request(tenant, job_id, index, data, extra)
        elif kind == READY and data.phase == "api":
            if len(tenant.inference_queue) >= 200:
                for counter in data.counts:
                    counter.overflow += 1
                data.phase = "done"
                self.log("inference_overflow", job_id, index)
            else:
                tenant.inference_queue[job_id] = data
                data.phase = "waiting"
                self.queued[INFERENCE] += 1
        elif kind == TIMEOUT and data.phase != "done":
            if data.phase == "waiting":
                del tenant.inference_queue[job_id]
                self.queued[INFERENCE] -= 1
            for counter in data.counts:
                counter.late += 1
            self.log("timeout_" + data.phase, job_id, index)
            # Уже запущенный запрос освободит слот лишь при FINISH_I.
            data.phase = "done"
        elif kind == FINISH_I:
            self.busy[INFERENCE] -= 1
            if data.phase == "running":
                delay = (self.now - data.arrival) / SECOND
                for counter in data.counts:
                    counter.delays.append(delay)
                    if self.now - data.stamp > STALE_AGE:
                        counter.stale += 1
                data.phase = "done"
                self.log("inference_ok", job_id, index, data.version)
        elif kind == ARRIVE_T:
            self.training_input += 1
            if len(tenant.training_queue) >= 2:
                self.training_overflow += 1
                self.log("training_overflow", job_id, index)
            else:
                job = Job(job_id, index, data, self.now, training=True, validation=extra)
                tenant.training_queue.append(job)
                self.queued[TRAINING] += 1
        elif kind == FINISH_T:
            self.busy[TRAINING] -= 1
            self.schedule(self.now + VALIDATION_TIME, VALIDATE, data)
        elif kind == VALIDATE:
            tenant.training_active = False
            accepted = data.validation < self.acceptance
            if accepted:
                tenant.stamp = data.ready
                tenant.version += 1
            if self.now <= HORIZON:
                if accepted:
                    self.training_accepted += 1
                    self.training_elapsed += (self.now - data.ready) / SECOND
                else:
                    self.training_rejected += 1
            self.log("published" if accepted else "rejected", job_id, index, tenant.version)

    def check_capacity(self):
        slots_i = self.config.inference_slots
        slots_t = self.config.training_slots
        if min(*self.busy, *self.queued) < 0:
            raise RuntimeError("Отрицательная длина очереди или занятость")
        if slots_t:
            if self.busy[INFERENCE] > slots_i or self.busy[TRAINING] > slots_t:
                raise RuntimeError("Превышена мощность раздельного пула")
        elif sum(self.busy) > slots_i:
            raise RuntimeError("Превышена мощность общего пула")

    def run(self, trace):
        """Выбирает ближайшее поступление или событие из календаря."""
        arrivals = iter(trace)
        arrival = next(arrivals, None)
        while arrival is not None or self.calendar:
            first = arrival
            if self.calendar and (first is None or self.calendar[0] < first):
                first = self.calendar[0]
            if first[0] > HORIZON + DEADLINE:
                break
            self.account_time(first[0])
            self.now = first[0]

            # Сначала обрабатываем все события одного момента, затем запускаем работы.
            while True:
                internal = self.calendar[0] if self.calendar else None
                if internal and internal[0] == self.now and (arrival is None or internal < arrival):
                    self.handle(heappop(self.calendar))
                elif arrival and arrival[0] == self.now:
                    self.handle(arrival)
                    arrival = next(arrivals, None)
                else:
                    break
            self.dispatch(INFERENCE)
            if self.config.training_slots:
                self.dispatch(TRAINING)
            self.check_capacity()
        self.account_time(HORIZON)
        return self.results()

    def results(self):
        requests = []
        for number, tenant in enumerate(self.tenants, 1):
            requests.append(["all", number, *tenant.all_requests.row()])
            requests.append(["window", number, *tenant.window_requests.row()])

        span = HORIZON - WARM_UP
        slots_i = self.config.inference_slots
        slots_t = self.config.training_slots
        busy_i, busy_t = self.busy_area
        unfinished = (self.training_input - self.training_accepted
                      - self.training_rejected - self.training_overflow)
        update_mean = None
        if self.training_accepted:
            update_mean = self.training_elapsed / self.training_accepted
        resources = [
            busy_i / SECOND, busy_t / SECOND, (busy_i + busy_t) / ((slots_i + slots_t) * span),
            busy_i / (slots_i * span), busy_t / (slots_t * span) if slots_t else None,
            self.queue_area[INFERENCE] / span, self.queue_area[TRAINING] / span,
            *self.max_queue, self.training_input, self.training_accepted, self.training_rejected,
            self.training_overflow, unfinished, update_mean,
        ]
        return requests, resources, self.journal
