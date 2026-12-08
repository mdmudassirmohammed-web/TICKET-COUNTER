"""Discrete-event simulation of a ticket counter.

Customers arrive at random, join ONE waiting line (a FIFO queue) and are
served by the next free counter.

Data structures
---------------
* ``collections.deque``  - the waiting line (first come, first served).
* ``heapq`` (min-heap)   - the event list, so events are always handled in
  time order.
"""
import heapq
import math
import random
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Sequence

# Event kinds. Departure has the smaller number so that when a departure and
# an arrival happen at the same instant, the counter is freed first and the
# arriving customer can be served immediately.
DEPARTURE = 0
ARRIVAL = 1


@dataclass(frozen=True)
class SimulationResult:
    """Summary statistics of one simulation run (times in minutes)."""

    customers_served: int
    average_wait: float
    max_wait: float
    percent_waited: float      # share of customers who had to wait (0-100)
    average_line_length: float
    utilisation: float         # 0.0 - 1.0, busy time / (counters * total time)
    finish_time: float         # time the last customer leaves


def _validate(arrival_times: Sequence[float],
              service_times: Sequence[float],
              num_counters: int) -> None:
    if not isinstance(num_counters, int) or num_counters < 1:
        raise ValueError("num_counters must be an integer >= 1")
    if len(service_times) < len(arrival_times):
        raise ValueError("need one service time per arrival")
    if any(t < 0 for t in arrival_times):
        raise ValueError("arrival times must not be negative")
    if any(a > b for a, b in zip(arrival_times, arrival_times[1:])):
        raise ValueError("arrival times must be in increasing order")
    if any(s < 0 for s in service_times):
        raise ValueError("service times must not be negative")


def simulate(arrival_times: Sequence[float],
             service_times: Sequence[float],
             num_counters: int) -> SimulationResult:
    """Run the simulation on a fixed list of arrivals and service times.

    ``service_times[i]`` is how long customer ``i`` needs at a counter.
    Being deterministic, this function is easy to test by hand.
    """
    _validate(arrival_times, service_times, num_counters)
    n = len(arrival_times)
    if n == 0:
        return SimulationResult(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    events: list = []          # heap of (time, kind, sequence, customer)
    seq = 0
    for i, t in enumerate(arrival_times):
        heapq.heappush(events, (t, ARRIVAL, seq, i))
        seq += 1

    line: deque = deque()      # customers waiting, oldest on the left
    busy = 0                   # counters currently serving someone
    clock = 0.0
    line_area = 0.0            # integral of line length over time
    busy_area = 0.0            # integral of busy counters over time
    waits: List[float] = []

    while events:
        time, kind, _, cust = heapq.heappop(events)
        elapsed = time - clock
        line_area += len(line) * elapsed
        busy_area += busy * elapsed
        clock = time

        if kind == ARRIVAL:
            line.append(cust)
        else:
            busy -= 1

        while line and busy < num_counters:
            nxt = line.popleft()
            waits.append(clock - arrival_times[nxt])
            busy += 1
            heapq.heappush(events,
                           (clock + service_times[nxt], DEPARTURE, seq, nxt))
            seq += 1

    has_time = clock > 0
    return SimulationResult(
        customers_served=n,
        average_wait=sum(waits) / n,
        max_wait=max(waits),
        percent_waited=100.0 * sum(1 for w in waits if w > 1e-12) / n,
        average_line_length=line_area / clock if has_time else 0.0,
        utilisation=busy_area / (clock * num_counters) if has_time else 0.0,
        finish_time=clock,
    )


def generate_workload(arrival_rate: float, mean_service: float,
                      duration: float, seed: Optional[int] = None):
    """Random arrivals (Poisson process) and exponential service times.

    ``arrival_rate`` is customers per minute, ``mean_service`` is minutes.
    Customers arrive only while the counter is open (0 .. duration).
    """
    if arrival_rate <= 0:
        raise ValueError("arrival_rate must be > 0")
    if mean_service <= 0:
        raise ValueError("mean_service must be > 0")
    if duration < 0:
        raise ValueError("duration must not be negative")

    rng = random.Random(seed)
    arrivals: List[float] = []
    t = rng.expovariate(arrival_rate)
    while t <= duration:
        arrivals.append(t)
        t += rng.expovariate(arrival_rate)
    services = [rng.expovariate(1.0 / mean_service) for _ in arrivals]
    return arrivals, services


def run_simulation(arrival_rate: float, mean_service: float,
                   num_counters: int, duration: float,
                   seed: Optional[int] = None) -> SimulationResult:
    """Generate a random workload and simulate it."""
    arrivals, services = generate_workload(arrival_rate, mean_service,
                                           duration, seed)
    return simulate(arrivals, services, num_counters)


def erlang_c_wait(arrival_rate: float, mean_service: float,
                  num_counters: int) -> Optional[float]:
    """Theoretical average wait for an M/M/c queue (Erlang C formula).

    Returns ``None`` when the counters cannot keep up (load >= 1), because
    the line then grows without limit.
    """
    if arrival_rate <= 0 or mean_service <= 0 or num_counters < 1:
        raise ValueError("rate, service time and counters must be positive")
    offered = arrival_rate * mean_service      # work arriving, in "counters"
    rho = offered / num_counters
    if rho >= 1:
        return None
    partial = sum(offered ** k / math.factorial(k) for k in range(num_counters))
    top = offered ** num_counters / math.factorial(num_counters) / (1 - rho)
    prob_wait = top / (partial + top)
    return prob_wait / (num_counters / mean_service - arrival_rate)


# ----------------------------------------------------------------------
# Demo: edit the numbers below and run the file (works in Colab, Replit,
# OnlineGDB, IDLE, VS Code).
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import statistics

    RATE = 1.5        # customers arriving per minute
    SERVICE = 1.6     # average service time (minutes)
    COUNTERS = 3      # open counters
    DURATION = 480    # opening time (minutes)
    RUNS = 10         # runs to average
    SEED = 42         # use None for different results every time

    def avg(c, field):
        rs = [run_simulation(RATE, SERVICE, c, DURATION,
                             None if SEED is None else SEED + i)
              for i in range(RUNS)]
        return statistics.mean(getattr(r, field) for r in rs)

    print(f"Arrivals/min {RATE}, service {SERVICE} min, "
          f"{COUNTERS} counters, {DURATION} min day, {RUNS} runs\n")
    print(f"Customers served    : {avg(COUNTERS, 'customers_served'):.0f}")
    print(f"Average wait (min)  : {avg(COUNTERS, 'average_wait'):.2f}")
    print(f"Longest wait (min)  : {avg(COUNTERS, 'max_wait'):.2f}")
    print(f"Customers who waited: {avg(COUNTERS, 'percent_waited'):.1f}%")
    print(f"Average line length : {avg(COUNTERS, 'average_line_length'):.2f}")
    print(f"Counter utilisation : {avg(COUNTERS, 'utilisation') * 100:.1f}%")
    th = erlang_c_wait(RATE, SERVICE, COUNTERS)
    print("Theory avg wait     :",
          "unstable" if th is None else f"{th:.2f} min")

    print("\nCounters  Avg wait  Utilisation   Theory")
    for c in range(1, 6):
        th = erlang_c_wait(RATE, SERVICE, c)
        print(f"{c:>8} {avg(c, 'average_wait'):9.2f} "
              f"{avg(c, 'utilisation') * 100:10.1f}% "
              f"{'unstable' if th is None else format(th, '8.2f'):>9}")

    # tiny hand-checked example: answer must be 2.0
    r = simulate([0, 1, 2], [4, 1, 1], 1)
    print("\nCheck: average wait should be 2.0 ->", r.average_wait)
