from collections.abc import Callable
from typing import Any, Literal
import numpy as np
from scipy import stats


def ttest_2samp(
    sample_test: np.ndarray,
    sample_ctrl: np.ndarray,
    *,
    equal_var: bool = False,
    alternative: Literal['two-sided', 'greater', 'less'] = 'two-sided',
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Двухвыборочный t-тест (Уэлча или Стьюдента)."""
    n_t, n_c = len(sample_test), len(sample_ctrl)
    diff = float(np.mean(sample_test) - np.mean(sample_ctrl))
    var_t = float(np.var(sample_test, ddof=1))
    var_c = float(np.var(sample_ctrl, ddof=1))

    if equal_var:
        df = float(n_t + n_c - 2)
        pooled_var = ((n_t - 1) * var_t + (n_c - 1) * var_c) / df
        se = float(np.sqrt(pooled_var * (1.0 / n_t + 1.0 / n_c)))
    else:
        v_t, v_c = var_t / n_t, var_c / n_c
        se = float(np.sqrt(v_t + v_c))
        df = (
            float(
                (v_t + v_c) ** 2
                / ((v_t**2) / (n_t - 1) + (v_c**2) / (n_c - 1))
            )
            if se > 0.0
            else float(n_t + n_c - 2)
        )

    # В функции ttest_2samp:
    if se == 0.0:
        if diff == 0.0:
            return 0.0, 1.0
        t_stat = float(np.copysign(np.inf, diff))
    else:
        t_stat = float(diff / se)

    if alternative == 'two-sided':
        p_value = float(2.0 * stats.t.sf(abs(t_stat), df=df))
    elif alternative == 'greater':
        p_value = float(stats.t.sf(t_stat, df=df))
    elif alternative == 'less':
        p_value = float(stats.t.cdf(t_stat, df=df))
    else:
        raise ValueError(
            "alternative должен быть 'two-sided', 'greater' или 'less'."
        )

    return t_stat, p_value



def bootstrap_2samp(
    sample_test: np.ndarray,
    sample_ctrl: np.ndarray,
    *,
    n_boot: int = 5000,
    batch_size: int = 500,
    alternative: Literal['two-sided', 'greater', 'less'] = 'two-sided',
    alpha: float = 0.05,
    random_state: int | None = None,
): 
    """Векторизованный батчевый бутстрэп для разницы средних."""
    n_t, n_c = len(sample_test), len(sample_ctrl)
    rng = np.random.default_rng(random_state)
    boot_diffs = np.empty(n_boot, dtype=float)

    for start in range(0, n_boot, batch_size):
        end = min(start + batch_size, n_boot)
        curr_batch = end - start
        idx_t = rng.integers(0, n_t, size=(curr_batch, n_t))
        idx_c = rng.integers(0, n_c, size=(curr_batch, n_c))
        boot_diffs[start:end] = np.mean(sample_test[idx_t], axis=1) - np.mean(
            sample_ctrl[idx_c], axis=1
        )

    ci_low, ci_high = np.percentile(
        boot_diffs, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)]
    )
    p_left = float(np.mean(boot_diffs <= 0.0))
    p_right = float(np.mean(boot_diffs >= 0.0))

    if alternative == 'two-sided':
        p_value = float(min(1.0, 2.0 * min(p_left, p_right)))
    elif alternative == 'greater':
        p_value = p_left
    elif alternative == 'less':
        p_value = p_right
    else:
        raise ValueError(
            "alternative должен быть 'two-sided', 'greater' или 'less'."
        )

    return p_value

def _extract_pvalue(result: Any) -> float | None:
    """Извлекает p-value из числа, словаря, результата SciPy или кортежа (stat, pvalue)."""
    if isinstance(
        result, (int, float, np.integer, np.floating)
    ) and not isinstance(result, (bool, np.bool_)):
        return float(result)
    if isinstance(result, dict):
        val = result.get('p_value', result.get('pvalue'))
        return float(val) if val is not None else None
    if hasattr(result, 'pvalue'):
        return float(result.pvalue)
    if hasattr(result, 'p_value'):
        return float(result.p_value)
    if (
        isinstance(result, tuple)
        and len(result) == 2
        and isinstance(result[1], (int, float, np.integer, np.floating))
        and not isinstance(result[1], (bool, np.bool_))
    ):
        return float(result[1])
    return None

def cuped_ab_test(
    y_test: np.ndarray | list[float],
    x_test: np.ndarray | list[float],
    y_ctrl: np.ndarray | list[float],
    x_ctrl: np.ndarray | list[float],
    test_func: Callable[..., Any] = ttest_2samp,
    **test_kwargs: Any,
) -> dict[str, Any]:
    """Применяет CUPED и передаёт очищенные метрики в указанную функцию теста.

    Args:
        y_test: целевая метрика тестовой группы во время эксперимента.
        x_test: ковариата тестовой группы до эксперимента (допускаются NaN).
        y_ctrl: целевая метрика контрольной группы во время эксперимента.
        x_ctrl: ковариата контрольной группы до эксперимента (допускаются NaN).
        test_func: функция статистического критерия с сигнатурой
          test_func(y_test_cuped, y_ctrl_cuped, **test_kwargs). Подойдут как
          пользовательские функции (ttest_2samp, ztest_2samp, bootstrap_2samp),
          так и функции из SciPy (например, scipy.stats.ttest_ind).
        **test_kwargs: дополнительные именованные аргументы для test_func.

    Returns:
        Словарь с именем теста, очищенным приростом, относительным приростом,
        p-value, полным результатом test_func, theta, долей снижения дисперсии
        и скорректированными массивами Y_cuped.
    """
    if not callable(test_func):
        raise TypeError('Параметр test_func должен быть вызываемой функцией.')

    yt = np.asarray(y_test, dtype=float)
    xt = np.asarray(x_test, dtype=float)
    yc = np.asarray(y_ctrl, dtype=float)
    xc = np.asarray(x_ctrl, dtype=float)

    if any(arr.ndim != 1 for arr in (yt, xt, yc, xc)):
        raise ValueError('Все входные массивы должны быть одномерными.')
    if len(yt) != len(xt) or len(yc) != len(xc):
        raise ValueError(
            'Длины массивов метрики и ковариаты внутри группы должны совпадать.'
        )
    if len(yt) < 2 or len(yc) < 2:
        raise ValueError(
            'В каждой группе должно быть минимум по 2 наблюдения.'
        )
    if np.isnan(yt).any() or np.isnan(yc).any():
        raise ValueError('Целевая метрика y не должна содержать пропуски (NaN).')

    # 1. Расчёт CUPED-метрики с обработкой новых пользователей (NaN -> общее среднее)
    x_all = np.concatenate([xt, xc])
    y_all = np.concatenate([yt, yc])

    if np.all(np.isnan(x_all)):
        theta = 0.0
        yt_cuped = yt.copy()
        yc_cuped = yc.copy()
    else:
        x_mean = float(np.nanmean(x_all))
        xt_imp = np.where(np.isnan(xt), x_mean, xt)
        xc_imp = np.where(np.isnan(xc), x_mean, xc)
        x_all_imp = np.concatenate([xt_imp, xc_imp])

        var_x = float(np.var(x_all_imp, ddof=1))
        if var_x == 0.0:
            theta = 0.0
        else:
            cov_xy = float(np.cov(x_all_imp, y_all, ddof=1)[0, 1])
            theta = cov_xy / var_x

        yt_cuped = yt - theta * (xt_imp - x_mean)
        yc_cuped = yc - theta * (xc_imp - x_mean)

    # 2. Вызов переданной функции статистического теста
    test_result = test_func(yt_cuped, yc_cuped, **test_kwargs)

    # 3. Расчёт очищенного эффекта и снижения дисперсии
    diff = float(np.mean(yt_cuped) - np.mean(yc_cuped))
    ctrl_mean_raw = float(np.mean(yc))
    rel_lift = diff / ctrl_mean_raw if ctrl_mean_raw != 0.0 else np.nan

    n_t, n_c = len(yt_cuped), len(yc_cuped)
    var_diff_raw = float(np.var(yt, ddof=1) / n_t + np.var(yc, ddof=1) / n_c)
    var_diff_cuped = float(
        np.var(yt_cuped, ddof=1) / n_t + np.var(yc_cuped, ddof=1) / n_c
    )
    variance_reduction = (
        1.0 - var_diff_cuped / var_diff_raw if var_diff_raw > 0.0 else 0.0
    )

    return {
        'test_name': getattr(test_func, '__name__', repr(test_func)),
        'diff': diff,
        'relative_lift': float(rel_lift),
        'p_value': _extract_pvalue(test_result),
        'test_result': test_result,
        'theta': float(theta),
        'variance_reduction': float(variance_reduction),
        'y_test_cuped': yt_cuped,
        'y_ctrl_cuped': yc_cuped,
    }


# --- Примеры вызова с разными функциями ---
rng = np.random.default_rng(42)
n = 1000
cov = 300**2 * np.array([[1.0, 0.7], [0.7, 1.0]])

ctrl_data = rng.multivariate_normal([2000, 2000], cov, size=n)
test_data = rng.multivariate_normal([2000, 2000], cov, size=n)

x_ctrl, y_ctrl = ctrl_data[:, 0], ctrl_data[:, 1]
x_test, y_test = test_data[:, 0], test_data[:, 1] + 20.0

# 1. Собственные функции: t-тест, бутстрэп
r_t = cuped_ab_test(
    y_test, x_test, y_ctrl, x_ctrl, test_func=ttest_2samp, equal_var=False
)
r_b = cuped_ab_test(
    y_test,
    x_test,
    y_ctrl,
    x_ctrl,
    test_func=bootstrap_2samp,
    n_boot=5000,
    random_state=42,
)

tstat, p_t = ttest_2samp(y_test, y_ctrl)
p_b = bootstrap_2samp(y_test, y_ctrl)

for res in (r_t, r_b):
    print(
        f"{res['test_name']:<16} | diff = {res['diff']:6.2f} | "
        f"p-value = {res['p_value']:.4f} | "
        f"VR = {res['variance_reduction']:.1%}"
    )

print(f"t-test без CUPED: {p_t:.4f}")
print(f"bootstrap без CUPED: {p_b:.4f}")