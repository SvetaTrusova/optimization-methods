"""ЛР № 4, вариант 7. Запуск: python solver.py."""

from itertools import product


SCORES = (
    (0, 5, 9, 13, 16, 18, 19, 20, 21),         # Долина
    (0, 28, 14, 18, 21, 23, 24, 25, 26),       # Посёлок
    (0, 6, 11, 15, 18, 20, 21, 22, 23),        # База
)
TOTAL, MINIMUMS = 10, (1, 2, 1)  # Нулевой столбец служебный


def solve(scores, total, minimums):
    """Вернуть максимум, все планы, значения и оптимальные управления."""
    n = len(scores)
    if type(total) is not int or total < 0:
        raise ValueError("Объём ресурса должен быть целым и неотрицательным")
    if n == 0 or len(minimums) != n:
        raise ValueError("Каждому этапу нужен свой минимум")
    if any(type(m) is not int or m < 0 for m in minimums):
        raise ValueError("Минимумы должны быть целыми и неотрицательными")
    spare = total - sum(minimums)
    if spare < 0:
        raise ValueError("Ресурса меньше суммы минимумов")
    limits = tuple(m + spare for m in minimums)
    if any(len(row) <= limit for row, limit in zip(scores, limits)):
        raise ValueError("Неполная таблица оценок")

    values = [[None] * (total + 1) for _ in range(n + 1)]
    actions = [[[] for _ in range(total + 1)] for _ in range(n)]
    values[n][0] = 0  # None означает недостижимое состояние
    for k in range(n - 1, -1, -1):
        for s in range(total + 1):
            for u in range(minimums[k], min(s, limits[k]) + 1):
                future = values[k + 1][s - u]
                if future is None:
                    continue
                candidate = scores[k][u] + future
                best = values[k][s]
                if best is None or candidate > best:
                    values[k][s] = candidate
                    actions[k][s] = [u]
                elif candidate == best:
                    actions[k][s].append(u)

    plans, path = [], []

    def restore(k, s):
        if k == n:
            plans.append(tuple(path))
            return
        for u in actions[k][s]:
            path.append(u)
            restore(k + 1, s - u)
            path.pop()

    restore(0, total)
    return values[0][total], plans, values, actions


def brute_force(scores, total, minimums):
    ranges = [range(m, len(row)) for m, row in zip(minimums, scores)]
    feasible = [
        (sum(row[u] for row, u in zip(scores, plan)), plan)
        for plan in product(*ranges) if sum(plan) == total
    ]
    best = max(value for value, _ in feasible)
    return best, [plan for value, plan in feasible if value == best], len(feasible)


def check_examples():
    cases = (
        ("Нулевой ресурс", ((0,), (0,)), 0, (0, 0), (0, [(0, 0)])),
        ("Один этап", ((0, 2, 5),), 2, (0,), (5, [(2,)])),
        ("Нулевые оценки", ((0, 0), (0, 0)), 1, (0, 0),
         (0, [(0, 1), (1, 0)])),
        ("Равные оптимумы", ((0, 3), (0, 3)), 1, (0, 0),
         (3, [(0, 1), (1, 0)])),
        ("Всё одному", ((0, 1, 8), (0, 2, 3)), 2, (0, 0), (8, [(2, 0)])),
    )
    for label, scores, total, minimums, expected in cases:
        actual = solve(scores, total, minimums)[:2]
        assert actual == expected, (label, actual, expected)
        print(f"{label}: {actual}")
    for total, message in ((-1, "Объём ресурса"), (2, "Неполная таблица")):
        try:
            solve(((0, 1),), total, (0,))
        except ValueError as error:
            assert str(error).startswith(message), error
            print(f"Проверка ввода: {error}")
        else:
            raise AssertionError("Ожидалась ошибка ввода")


def main():
    best, plans, values, actions = solve(SCORES, TOTAL, MINIMUMS)
    print(f"Максимум: {best}. Оптимальные планы: {plans}")
    hand = (
        (2, 1, (6, 11, 15, 18, 20, 21, 22),
         ((1,), (2,), (3,), (4,), (5,), (6,), (7,))),
        (1, 3, (20, 25, 29, 33, 36, 39, 41),
         ((2,), (2,), (2, 3), (3,), (3, 4), (4,), (4, 5))),
        (0, 10, (49,), ((3, 4),)),
    )
    for k, start, expected_values, expected_actions in hand:
        for s, expected in enumerate(expected_values, start):
            assert values[k][s] == expected
            assert tuple(actions[k][s]) == expected_actions[s - start]
            print(f"Этап {k + 1}, остаток {s:2}: {values[k][s]:2}, выбор {actions[k][s]}")
    for plan in plans:
        assert sum(plan) == TOTAL
        assert all(m <= u < len(row) for m, u, row in zip(MINIMUMS, plan, SCORES))
        assert sum(row[u] for row, u in zip(SCORES, plan)) == best
    check_best, check_plans, feasible_count = brute_force(SCORES, TOTAL, MINIMUMS)
    assert (best, plans) == (check_best, check_plans)
    print(f"Полный перебор: {feasible_count} допустимых планов, максимум {check_best}")
    check_examples()


if __name__ == "__main__":
    main()
