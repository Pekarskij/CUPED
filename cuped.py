"""A/B-тест рекомендаций в видеосервисе. Запуск: python ab_demo.py"""

from collections.abc import Iterable
from math import inf, isfinite, sqrt
from statistics import mean, variance
from typing import Literal

import numpy as np
from scipy.stats import t as student_t


def cuped(
    x: Iterable[float],
    y: Iterable[float],
    x_pre: Iterable[float],
    y_pre: Iterable[float],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Возвращает скорректированные метрики двух групп и общий коэффициент theta.

    x и y — значения метрики во время эксперимента.
    x_pre и y_pre — значения ковариаты до эксперимента. Внутри каждой
    группы значения с одним индексом должны относиться к одному участнику.
    Размеры групп могут различаться.

    Коэффициент theta и среднее ковариаты оцениваются по обеим группам
    вместе. Если ковариата постоянна, theta = 0 и метрики сохраняются.
    """
    x = np.fromiter(x, dtype=float)
    y = np.fromiter(y, dtype=float)
    x_pre = np.fromiter(x_pre, dtype=float)
    y_pre = np.fromiter(y_pre, dtype=float)

    if x.size == 0 or y.size == 0:
        raise ValueError("Обе группы должны содержать наблюдения.")
    if x.size != x_pre.size or y.size != y_pre.size:
        raise ValueError("Длины x и x_pre, а также y и y_pre должны совпадать.")
    if not all(np.isfinite(values).all() for values in (x, y, x_pre, y_pre)):
        raise ValueError("Данные не должны содержать NaN или бесконечность.")

    pre = np.concatenate((x_pre, y_pre))
    if np.all(pre == pre[0]):
        return x, y, 0.0

    metric = np.concatenate((x, y))
    pre_mean = pre.mean()
    centered_pre = pre - pre_mean

    # theta = Cov(metric, pre) / Var(pre). Делители n - 1 сокращаются.
    covariance_sum = np.dot(metric - metric.mean(), centered_pre)
    variance_sum = np.dot(centered_pre, centered_pre)
    theta = float(covariance_sum / variance_sum)

    x_adjusted = x - theta * (x_pre - pre_mean)
    y_adjusted = y - theta * (y_pre - pre_mean)
    return x_adjusted, y_adjusted, theta


def t_test(
    x: Iterable[float],
    y: Iterable[float],
    *,
    equal_var: bool = False,
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
    alpha: float | None = None,
) -> tuple[float, float] | tuple[float, float, tuple[float, float]]:
    """Возвращает (t-статистика, p-значение) для H0: μx = μy.

    По умолчанию используется тест Уэлча. При equal_var=True применяется
    тест Стьюдента с предположением равенства дисперсий.

    Параметр alternative задаёт альтернативную гипотезу:
        "two-sided" — μx ≠ μy (по умолчанию)
        "less"      — μx < μy
        "greater"   — μx > μy

    Если указан уровень значимости alpha (например, 0.05), результат
    содержит третий элемент (нижняя граница, верхняя граница) для разности
    μx − μy с уровнем доверия 1 − alpha.
    Для "less" нижняя граница равна −∞, для "greater" верхняя равна +∞.
    """
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError('Для alternative укажите "two-sided", "less" или "greater".')
    if alpha is not None and not 0 < alpha < 1:
        raise ValueError("Уровень значимости alpha должен быть строго между 0 и 1.")

    x = list(map(float, x))
    y = list(map(float, y))
    n1, n2 = len(x), len(y)
    if n1 < 2 or n2 < 2:
        raise ValueError("В каждой выборке должно быть хотя бы два наблюдения.")
    if not all(map(isfinite, x)) or not all(map(isfinite, y)):
        raise ValueError("Выборки не должны содержать NaN или бесконечность.")

    mean1, mean2 = mean(x), mean(y)
    var1, var2 = variance(x), variance(y)
    if var1 == var2 == 0:
        raise ValueError("Обе выборки постоянны, стандартная ошибка равна нулю.")

    if equal_var:
        df = n1 + n2 - 2
        pooled_var = ((n1 - 1) * var1 + (n2 - 1) * var2) / df
        standard_error = sqrt(pooled_var * (1 / n1 + 1 / n2))
    else:
        v1, v2 = var1 / n1, var2 / n2
        standard_error = sqrt(v1 + v2)
        # Число степеней свободы по формуле Уэлча — Саттертуэйта.
        w1, w2 = v1 / (v1 + v2), v2 / (v1 + v2)
        df = 1 / (w1**2 / (n1 - 1) + w2**2 / (n2 - 1))

    difference = mean1 - mean2
    t = difference / standard_error
    if alternative == "less":
        p = student_t.cdf(t, df)
    elif alternative == "greater":
        p = student_t.sf(t, df)
    else:
        p = 2 * student_t.sf(abs(t), df)
    if alpha is None:
        return t, float(p)

    tail_probability = alpha / 2 if alternative == "two-sided" else alpha
    margin = float(student_t.isf(tail_probability, df)) * standard_error
    lower = -inf if alternative == "less" else difference - margin
    upper = inf if alternative == "greater" else difference + margin
    return t, float(p), (lower, upper)


def bootstrap(
    x: Iterable[float],
    y: Iterable[float],
    *,
    alternative: Literal["two-sided", "less", "greater"] = "two-sided",
    alpha: float | None = None,
    n_resamples: int = 10_000,
    seed: int | None = None,
) -> tuple[float, float] | tuple[float, float, tuple[float, float]]:
    """Возвращает (разность средних x и y, p-значение) для H0: μx = μy.

    Параметр alternative задаёт альтернативную гипотезу:
        "two-sided" — μx ≠ μy (по умолчанию)
        "less"      — μx < μy
        "greater"   — μx > μy

    При заданном alpha третий элемент результата — границы базового
    бутстреп-интервала (basic) для μx − μy с уровнем доверия 1 − alpha.
    Для "less" нижняя граница равна −∞, для "greater" верхняя равна +∞.

    n_resamples задаёт число повторений. Укажите seed для воспроизводимости.
    """
    if alternative not in ("two-sided", "less", "greater"):
        raise ValueError('Для alternative укажите "two-sided", "less" или "greater".')
    if alpha is not None and not 0 < alpha < 1:
        raise ValueError("Уровень значимости alpha должен быть строго между 0 и 1.")
    if (
        isinstance(n_resamples, bool)
        or not isinstance(n_resamples, (int, np.integer))
        or n_resamples < 1
    ):
        raise ValueError("n_resamples должно быть положительным целым числом.")
    n_resamples = int(n_resamples)

    x = np.fromiter(x, dtype=float)
    y = np.fromiter(y, dtype=float)
    if x.size < 2 or y.size < 2:
        raise ValueError("В каждой выборке должно быть хотя бы два наблюдения.")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Выборки не должны содержать NaN или бесконечность.")
    if np.all(x == x[0]) and np.all(y == y[0]):
        raise ValueError("Обе выборки постоянны, стандартная ошибка равна нулю.")

    difference = float(x.mean() - y.mean())
    rng = np.random.default_rng(seed)
    # В каждой группе генерируем выборки с возвращением порциями для экономии памяти.
    means_x = np.empty(n_resamples)
    means_y = np.empty(n_resamples)
    for values, means in ((x, means_x), (y, means_y)):
        batch_size = max(1, 1_000_000 // values.size)
        for start in range(0, n_resamples, batch_size):
            stop = min(start + batch_size, n_resamples)
            samples = rng.choice(values, size=(stop - start, values.size), replace=True)
            means[start:stop] = samples.mean(axis=1)

    # При H0 распределение разности оцениваем по отклонениям от наблюдаемой разности.
    errors = (means_x - means_y) - difference
    # Поправка +1 исключает нулевое p-значение при конечном числе повторений.
    p_less = (np.count_nonzero(errors <= difference) + 1) / (n_resamples + 1)
    p_greater = (np.count_nonzero(errors >= difference) + 1) / (n_resamples + 1)
    if alternative == "less":
        p = p_less
    elif alternative == "greater":
        p = p_greater
    else:
        p = min(1.0, 2 * min(p_less, p_greater))
    if alpha is None:
        return difference, float(p)

    # Базовый интервал получаем вычитанием квантилей ошибки в обратном порядке.
    tail = alpha / 2 if alternative == "two-sided" else alpha
    lower = -inf if alternative == "less" else difference - np.quantile(errors, 1 - tail)
    upper = inf if alternative == "greater" else difference - np.quantile(errors, tail)
    return difference, float(p), (float(lower), float(upper))


if __name__ == "__main__":
    N_PER_GROUP = 1_000
    # Эффект выбран для демонстрации того, как CUPED повышает точность оценки.
    EFFECT_MINUTES = 5.0
    ALPHA = 0.05
    N_RESAMPLES = 10_000
    SEED = 42

    rng = np.random.default_rng(SEED)
    n_users = 2 * N_PER_GROUP

    # У каждого зрителя свой привычный уровень активности. В среднем это
    # 4 * 15 = 60 минут в неделю. Фактическое время меняется от недели к неделе.
    activity = rng.gamma(shape=4, scale=15, size=n_users)
    before = rng.gamma(shape=9, scale=activity / 9)
    during = rng.gamma(shape=9, scale=activity / 9)

    # Одни и те же индексы связывают наблюдения участника за обе недели.
    group_b, group_a = np.split(rng.permutation(n_users), 2)
    during[group_b] += EFFECT_MINUTES

    a, b = during[group_a], during[group_b]
    a_pre, b_pre = before[group_a], before[group_b]
    a_adj, b_adj, theta = cuped(a, b, a_pre, b_pre)

    print("Симуляция A/B-теста рекомендаций. Метрика - минуты просмотра на пользователя за неделю.")
    print(f"A - контроль, B - новые рекомендации. В каждой группе {N_PER_GROUP} человек.")
    print(f"Заданный эффект B - A = {EFFECT_MINUTES:+.2f} мин. Уровень значимости {ALPHA:g}.")
    print(f"До эксперимента     A = {a_pre.mean():.2f} мин, B = {b_pre.mean():.2f} мин")
    print(f"Во время теста      A = {a.mean():.2f} мин, B = {b.mean():.2f} мин")
    print(f"После CUPED         A = {a_adj.mean():.2f} мин, B = {b_adj.mean():.2f} мин")

    # Дисперсия разности двух независимых выборочных средних.
    var_before = a.var(ddof=1) / a.size + b.var(ddof=1) / b.size
    var_after = a_adj.var(ddof=1) / a.size + b_adj.var(ddof=1) / b.size
    print(f"\nCUPED: theta = {theta:.4f}")
    print(f"Снижение оценки дисперсии разности средних: {1 - var_after / var_before:.1%}")

    print(f"\nДвусторонние тесты. Бутстреп: {N_RESAMPLES} повторений.")
    print(f"{'Метрика':<16}{'Метод':<14}{'B - A, мин':>11}{'p-value':>11}"
          f"{1 - ALPHA:>9.0%} ДИ, мин      Эффект значим")
    for label, control, test in [("Исходная", a, b), ("После CUPED", a_adj, b_adj)]:
        # Обе функции вычитают второе среднее из первого, поэтому передаём B первой.
        _, p_t, ci_t = t_test(test, control, alpha=ALPHA)
        # Одинаковый seed даёт одни и те же повторные выборки до и после CUPED.
        difference, p_boot, ci_boot = bootstrap(
            test, control, alpha=ALPHA, n_resamples=N_RESAMPLES, seed=SEED + 1
        )
        for method, p, (lower, upper) in [
            ("Тест Уэлча", p_t, ci_t),
            ("Бутстреп", p_boot, ci_boot),
        ]:
            significant = "да" if p < ALPHA else "нет"
            print(f"{label:<16}{method:<14}{difference:>+11.2f}{p:>11.4f}"
                  f"     [{lower:+.2f}, {upper:+.2f}]    {significant}")
