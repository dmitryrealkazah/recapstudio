"""S04: сравнение на фиксированных входах, не сборка монтажного плана."""

import platform
import sys
from collections.abc import Iterator
from importlib.metadata import version
from itertools import pairwise, product
from time import perf_counter

from backend.edit.variants import Fragment, PhraseVariants

from . import Cut, Plan, Rows, cases, chain

type Score = tuple[int, int, int, int, int]


def duration(row: PhraseVariants) -> int:
    return row.interval.end_frame - row.interval.start_frame


def score(rows: Rows, plan: Plan) -> Score:
    covered = doubtful = direct = clips = distance = 0
    previous = None
    sources = []
    for row, cuts in zip(rows, plan, strict=True):
        fragments = next(
            v.fragments
            for v in row.variants
            if tuple(f.candidate.candidate_id for f in v.fragments)
            == tuple(c[0] for c in cuts)
        )
        cursor = row.interval.start_frame
        for f, (_, start, end) in zip(fragments, cuts, strict=True):
            length = end - start
            assert start in f.starts(length)
            sources.append((start, end))
            covered += length
            doubtful += length * (f.match.identity == "uncertain")
            direct += length * (f.match.role == "direct")
            clips += previous != (f.candidate.shot_id, start, cursor)
            cursor += length
            previous = (f.candidate.shot_id, end, cursor)
            distance += abs(start + end - 2 * (row.anchor_ms // 40))
        assert cursor <= row.interval.end_frame
    assert all(a[1] <= b[0] for a, b in pairwise(sorted(sources)))
    return covered, -doubtful, direct, -clips, -distance


def cuts(f: Fragment) -> Iterator[Cut]:
    for length in range(f.min_frames, f.max_frames + 1):
        for start in f.starts(length):
            yield f.candidate.candidate_id, start, start + length


def extend(row: PhraseVariants, prefix: Plan) -> Iterator[Plan]:
    for variant in row.variants:
        for option in product(*(cuts(f) for f in variant.fragments)):
            if sum(e - s for _, s, e in option) > duration(row):
                continue
            if not any(
                s < b and a < e
                for _, s, e in option
                for earlier in prefix
                for _, a, b in earlier
            ):
                yield prefix + (option,)


def exhaustive(rows: Rows) -> Iterator[Plan]:
    if not rows:
        yield ()
        return
    for prefix in exhaustive(rows[:-1]):
        yield from extend(rows[-1], prefix)


def greedy(rows: Rows) -> Plan:
    plan: Plan = ()
    for i, row in enumerate(rows, 1):
        plan = max(extend(row, plan), key=lambda p: score(rows[:i], p))
    return plan


def solve(rows: Rows) -> Plan:
    from ortools.sat.python import cp_model as cp  # type: ignore[import-not-found]

    model = cp.CpModel()
    intervals, lengths, doubts, actions = [], [], [], []
    pieces, joins, distances = [], [], []
    previous: list[tuple[str, cp.IntVar, cp.IntVar, cp.IntVar]] = []
    output: list[list[tuple[str, cp.IntVar, cp.IntVar, cp.IntVar]]] = []
    for row in rows:
        assert duration(row) > 0 and row.anchor_ms % 40 == 0
        choices = []
        row_sizes = []
        tails = []
        output.append([])
        for variant in row.variants:
            used = model.new_bool_var("")
            choices.append(used)
            sizes = []
            for index, f in enumerate(variant.fragments):
                bounds, core = f.candidate.available, f.match.core
                s = model.new_int_var(bounds.start, core.start, "")
                e = model.new_int_var(core.end, bounds.end, "")
                n = model.new_int_var(0, f.max_frames, "")
                model.add(n == 0).only_enforce_if(~used)
                intervals.append(model.new_optional_interval_var(s, n, e, used, ""))
                output[-1].append((f.candidate.candidate_id, used, s, e))
                sizes.append(n)
                row_sizes.append(n)
                pieces.append(used)
                if f.match.identity == "uncertain":
                    doubts.append(n)
                if f.match.role == "direct":
                    actions.append(n)
                anchor = row.anchor_ms // 40
                distance = model.new_int_var(0, 2 * max(anchor, bounds.end), "")
                delta = s + e - 2 * anchor
                model.add(distance >= delta).only_enforce_if(used)
                model.add(distance >= -delta).only_enforce_if(used)
                distances.append(distance)

                # В T13 внутри варианта планы различны. Стык возможен только
                # между концом полной реплики и началом следующей.
                if index == 0:
                    for shot, last, present, total in previous:
                        if shot == f.candidate.shot_id:
                            join = model.new_bool_var("")
                            model.add_bool_and([used, present]).only_enforce_if(join)
                            model.add(last == s).only_enforce_if(join)
                            model.add(
                                total == row.interval.start_frame
                            ).only_enforce_if(join)
                            joins.append(join)
            if sizes:
                finish = model.new_int_var(
                    row.interval.start_frame, row.interval.end_frame, ""
                )
                model.add(finish == row.interval.start_frame + sum(sizes))
                tails.append((f.candidate.shot_id, e, used, finish))
        model.add_exactly_one(choices)
        coverage = model.new_int_var(0, duration(row), "")
        model.add(coverage == sum(row_sizes))
        lengths.append(coverage)
        previous = tails
    model.add_no_overlap(intervals)

    solver = cp.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 1
    solver.parameters.max_time_in_seconds = 3
    # OR-Tools 9.15.6755: с presolve второй этап даёт ложный INFEASIBLE
    # на одноимённом контрольном входе (см. README).
    solver.parameters.cp_model_presolve = False
    objectives = (
        sum(lengths),
        -sum(doubts),
        sum(actions),
        sum(joins) - sum(pieces),
        -sum(distances),
    )
    values = []
    for stage, objective in enumerate(objectives, 1):
        model.maximize(objective)
        status = solver.solve(model)
        if status != cp.OPTIMAL:
            raise RuntimeError(
                f"stage={stage}: {solver.status_name(status)}; нет доказательства"
            )
        best = int(solver.value(objective))
        values.append(best)
        model.add(objective == best)
    plan = tuple(
        tuple(
            (cid, int(solver.value(s)), int(solver.value(e)))
            for cid, used, s, e in row_vars
            if solver.value(used)
        )
        for row_vars in output
    )
    assert tuple(values) == score(rows, plan)
    return plan


def main() -> None:
    if not __debug__:
        raise RuntimeError("Запустите без -O для проверки ответов")
    print(platform.platform(), platform.python_version(), version("ortools"))
    rows, expected = chain(128)
    started = perf_counter()
    actual = solve(rows)
    elapsed = perf_counter() - started
    assert actual == expected
    print("chain128 OPTIMAL x5", score(rows, actual), f"{elapsed:.3f}s")
    if sys.platform == "linux":
        import resource

        print("peak RSS MiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    elif sys.platform == "win32":
        import os
        import subprocess

        peak = subprocess.check_output(
            [
                "powershell.exe",
                "-NoProfile",
                "-Command",
                f"(Get-Process -Id {os.getpid()}).PeakWorkingSet64",
            ]
        )
        print("peak working set MiB", int(peak) / 2**20)
    for name, rows, expected in cases():
        local = greedy(rows)
        best = max(exhaustive(rows), key=lambda p: score(rows, p))
        actual = solve(rows)
        assert actual == expected == best, (name, actual, expected, best)
        print(
            name,
            "greedy",
            score(rows, local),
            "OPTIMAL x5",
            score(rows, actual),
            actual,
        )


if __name__ == "__main__":
    main()
