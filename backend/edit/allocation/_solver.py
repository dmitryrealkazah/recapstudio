from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import pairwise
from threading import Event, Thread

from ortools.sat.python import cp_model as cp

from backend.contracts import Frames, Placement
from backend.edit.variants import Fragment, PhraseVariants, Variant

type Rows = tuple[PhraseVariants, ...]
type Cuts = tuple[tuple[Fragment, Frames], ...]


def _duration(row: PhraseVariants) -> int:
    return row.interval.end_frame - row.interval.start_frame


# @requirement REQ-EDIT-007
def _retain(row: PhraseVariants, prior: list[Placement]) -> Variant:
    ids = {p.candidate_id for p in prior}
    old = [
        v
        for v in row.variants
        if any(f.candidate.candidate_id in ids for f in v.fragments)
    ]
    pid = row.interval.phrase_id
    if len(old) != 1 or len(old[0].fragments) != len(prior):
        raise ValueError(f"Нужен один вариант прежнего выбора: {pid}")
    variant = old[0]
    covered = 0
    for f, p in zip(variant.fragments, prior, strict=True):
        # После объединения карт у прежних кадров может смениться shot_id.
        length = p.source.end - p.source.start
        if not (
            f.candidate.candidate_id == f.match.candidate_id == p.candidate_id
            and f.candidate.available == p.source
            and f.max_frames == length
            and p.source.start <= f.match.core.start < f.match.core.end <= p.source.end
        ):
            raise ValueError(f"Не совпадает прежний фрагмент: {pid}")
        covered += length
    if variant.max_frames != covered or (
        covered > _duration(row)
        and (
            not row.allow_extension
            or covered != sum(f.min_frames for f in variant.fragments)
        )
    ):
        raise ValueError(f"Не совпадает прежнее покрытие: {pid}")
    return variant


# @requirement REQ-EDIT-007
def _groups(rows: Rows) -> list[list[PhraseVariants]]:
    parents = list(range(len(rows)))

    def root(i: int) -> int:
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    # Для цепочки перекрытий достаточно хранить интервал с самым дальним концом.
    spans = {
        (f.candidate.available.start, f.candidate.available.end, i)
        for i, row in enumerate(rows)
        for v in row.variants
        for f in v.fragments
    }
    limit = owner = 0
    for start, end, i in sorted(spans):
        if start < limit:
            parents[root(i)] = root(owner)
        if end > limit:
            limit, owner = end, i

    # Касание без пересечения тоже связывает строки, если возможен общий клип.
    for i, j in pairwise(k for k, row in enumerate(rows) if _duration(row)):
        tails = {
            (v.fragments[-1].candidate.shot_id, v.fragments[-1].candidate.available.end)
            for v in rows[i].variants
            if v.max_frames >= _duration(rows[i])
        }
        for variant in rows[j].variants:
            if variant.fragments:
                c = variant.fragments[0].candidate
                if (c.shot_id, c.available.start) in tails:
                    parents[root(j)] = root(i)

    groups: dict[int, list[PhraseVariants]] = {}
    for i, row in enumerate(rows):
        if row.max_coverage:
            groups.setdefault(root(i), []).append(row)
    return list(groups.values())


@dataclass(frozen=True)
class _Piece:
    fragment: Fragment
    used: cp.IntVar
    start: cp.IntVar
    end: cp.IntVar
    size: cp.IntVar
    distance: cp.IntVar
    interval: cp.IntervalVar


def _piece(
    model: cp.CpModel, f: Fragment, used: cp.IntVar, anchor: int, scale: int
) -> _Piece:
    bounds, core = f.candidate.available, f.match.core
    start = model.new_int_var(bounds.start, core.start, "")
    end = model.new_int_var(core.end, bounds.end, "")
    size = model.new_int_var(0, f.max_frames, "")
    model.add(size == 0).only_enforce_if(~used)
    interval = model.new_optional_interval_var(start, size, end, used, "")
    # Общий знаменатель для удвоенных расстояний всей группы.
    delta = (start + end) * scale - anchor
    distance = model.new_int_var(0, max(anchor, 2 * bounds.end * scale), "")
    model.add(distance >= delta).only_enforce_if(used)
    model.add(distance >= -delta).only_enforce_if(used)
    return _Piece(f, used, start, end, size, distance, interval)


def _order(v: Variant) -> tuple[bool, tuple[str, ...]]:
    return not v.fragments, tuple(f.candidate.candidate_id for f in v.fragments)


def _check(stop: Event | None) -> None:
    if stop is not None and stop.is_set():
        raise InterruptedError("Распределение кадров остановлено")


# @requirement REQ-RUN-005
@contextmanager
def _watch(solver: cp.CpSolver, stop: Event | None) -> Iterator[None]:
    if stop is None:
        yield
        return
    done = Event()

    def watch() -> None:
        while not done.wait(0.05):
            if stop.is_set():
                # В промежутке между проверкой и входом в solve запрос
                # может быть потерян: повторяем до выхода из поиска.
                solver.stop_search()

    watcher = Thread(target=watch, name="CP-SAT-stop")
    watcher.start()
    try:
        yield
    finally:
        done.set()
        watcher.join()


def _optimal(
    model: cp.CpModel, solver: cp.CpSolver, stage: int, stop: Event | None
) -> None:
    _check(stop)
    status = solver.solve(model)
    _check(stop)
    if status != cp.OPTIMAL:
        raise RuntimeError(
            f"CP-SAT, этап {stage}: {solver.status_name(status)}, оптимум не доказан"
        )


def _solve(
    rows: list[PhraseVariants],
    rate: Fraction,
    stop: Event | None,
    retained: dict[str, Variant],
) -> dict[str, Cuts]:
    model = cp.CpModel()
    coverage: list[cp.IntVar] = []
    extensions: list[cp.LinearExpr] = []
    joins = []
    pieces: dict[str, list[_Piece]] = {}
    strategies: list[tuple[list[cp.IntVar], list[cp.IntVar]]] = []
    previous: list[_Piece] = []
    for i, row in enumerate(rows):
        _check(stop)
        choices, tails = [], []
        positions: list[cp.IntVar] = []
        heads = []
        current: list[_Piece] = []
        pieces[row.interval.phrase_id] = current
        old = retained.get(row.interval.phrase_id)
        keep = None
        target = _duration(row)
        excess: list[cp.LinearExpr] = []
        for variant in sorted(row.variants, key=_order):
            used = model.new_bool_var("")
            choices.append(used)
            # @requirement REQ-SUB-010
            # Только обязательные ядра выбранного варианта могут выйти за цель.
            if row.allow_extension and variant.min_frames > target:
                excess.append((variant.min_frames - target) * used)
            if variant is old:
                keep = used
            for index, f in enumerate(variant.fragments):
                p = _piece(
                    model, f, used, row.anchor_ms * rate.numerator, rate.denominator
                )
                current.append(p)
                positions.extend((p.start, p.end))
                if index == 0:
                    heads.append(p)
            if variant.fragments:
                tails.append(current[-1])

        # В варианте T13 планы различны. Соседи группы не всегда соседи на V1.
        if i and rows[i - 1].interval.end_frame == row.interval.start_frame:
            for last in previous:
                for first in heads:
                    if (
                        last.fragment.candidate.shot_id
                        != first.fragment.candidate.shot_id
                    ):
                        continue
                    join = model.new_bool_var("")
                    model.add_bool_and([first.used, last.used]).only_enforce_if(join)
                    model.add(last.end == first.start).only_enforce_if(join)
                    model.add(coverage[-1] == _duration(rows[i - 1])).only_enforce_if(
                        join
                    )
                    joins.append(join)
        previous = tails
        strategies.append((choices, positions))
        model.add_exactly_one(choices)
        total = model.new_int_var(0, target, "")
        model.add(total == sum(p.size for p in current) - sum(excess))
        extensions.extend(excess)
        # @requirement REQ-EDIT-007
        # Сумма прежних максимумов достижима только на исходных границах.
        if old is not None and keep is not None:
            model.add(total >= min(target, old.max_frames) + 1 - keep)
        coverage.append(total)

    all_parts = [p for parts in pieces.values() for p in parts]
    # @requirement REQ-EDIT-004
    model.add_no_overlap([p.interval for p in all_parts])
    solver = cp.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 1
    # S04: с presolve OR-Tools 9.15.6755 даёт ложный INFEASIBLE на втором этапе.
    solver.parameters.cp_model_presolve = False
    # @requirement REQ-EDIT-006
    # @requirement REQ-SEL-007
    objectives = (
        sum(coverage),
        *((-sum(extensions),) if extensions else ()),
        -sum(p.size for p in all_parts if p.fragment.match.identity == "uncertain"),
        sum(p.size for p in all_parts if p.fragment.match.role == "direct"),
        # @requirement REQ-EDIT-008
        sum(joins) - sum(p.used for p in all_parts),
        -sum(p.distance for p in all_parts),
    )
    with _watch(solver, stop):
        for stage, objective in enumerate(objectives, 1):
            model.maximize(objective)
            _optimal(model, solver, stage, stop)
            model.add(objective == int(solver.value(objective)))

        # На множестве оптимумов один поиск в порядке CSV, затем ID, начало и конец.
        model.model_proto.clear_objective()
        for choices, positions in strategies:
            model.add_decision_strategy(choices, cp.CHOOSE_FIRST, cp.SELECT_MAX_VALUE)
            model.add_decision_strategy(positions, cp.CHOOSE_FIRST, cp.SELECT_MIN_VALUE)
        solver.parameters.search_branching = cp.FIXED_SEARCH
        solver.parameters.symmetry_level = 0
        _optimal(model, solver, len(objectives) + 1, stop)
    return {
        pid: tuple(
            (p.fragment, Frames(int(solver.value(p.start)), int(solver.value(p.end))))
            for p in parts
            if solver.value(p.used)
        )
        for pid, parts in pieces.items()
    }


def choose(
    rows: Rows,
    source_fps: Fraction,
    *,
    stop: Event | None = None,
    prior: tuple[Placement, ...] = (),
) -> dict[str, Cuts]:
    _check(stop)
    retained: dict[str, Variant] = {}
    if prior:
        by_phrase: dict[str, list[Placement]] = {}
        for placement in prior:
            by_phrase.setdefault(placement.phrase_id, []).append(placement)
        filtered = []
        for row in rows:
            _check(stop)
            pid = row.interval.phrase_id
            if pid in by_phrase:
                old = retained[pid] = _retain(row, by_phrase.pop(pid))
                variants = tuple(
                    v
                    for v in row.variants
                    if v is old or min(_duration(row), v.max_frames) > old.max_frames
                )
                row = replace(row, variants=variants)
            filtered.append(row)
        if by_phrase:
            raise ValueError(f"Нет реплики прежнего выбора: {next(iter(by_phrase))}")
        rows = tuple(filtered)
    selected = {}
    for group in _groups(rows):
        selected.update(_solve(group, 2 * source_fps / 1000, stop, retained))
    _check(stop)
    return selected
