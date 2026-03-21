import time

import numpy as np
from scipy.interpolate import interp1d


def lookup_table_method(
    temp_samples: np.ndarray,
    material_param_array: np.ndarray,
) -> np.ndarray:
    """Lookup table approach."""
    temp_samples_rounded = np.clip(
        np.round(temp_samples).astype(int),
        0,
        len(material_param_array) - 1,
    )
    material_param_values = material_param_array[temp_samples_rounded]
    return material_param_values


def numpy_interp_method(
    temp_samples: np.ndarray,
    temp_measured: np.ndarray,
    material_measured: np.ndarray,
) -> np.ndarray:
    """NumPy linear interpolation."""
    return np.interp(temp_samples, temp_measured, material_measured)


def scipy_cubic_method(
    temp_samples: np.ndarray,
    interpolator: interp1d,
) -> np.ndarray:
    """SciPy cubic interpolation (using pre-built interpolator)."""
    return interpolator(temp_samples)


def benchmark(
    method_func,
    *args,
    n_runs=10000,
    n_warmup=100,
):
    """Benchmark a method with multiple runs for accurate timing."""
    for _ in range(n_warmup):
        method_func(*args)
    times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        _ = method_func(*args)
        times.append(time.perf_counter() - start)
    return np.mean(times), np.std(times)


def compare_efficiency(seed=6020):
    """Compare efficiency and accuracy of three temperature update methods."""
    rng = np.random.default_rng(seed)

    measured_material_parameters = 50 + 0.1 * np.arange(1001)
    measured_temperature_range = np.arange(0, 1001, 1)
    sampled_temperatures = rng.uniform(0, 1000, 10000)

    # Pre-build interpolators for fair comparison
    cubic_interpolator = interp1d(
        measured_temperature_range,
        measured_material_parameters,
        kind='cubic',
    )

    # 1. Lookup Table
    lookup_time, lookup_std = benchmark(
        lookup_table_method,
        sampled_temperatures,
        measured_material_parameters,
    )

    # 2. NumPy Interpolation
    numpy_time, numpy_std = benchmark(
        numpy_interp_method,
        sampled_temperatures,
        measured_temperature_range,
        measured_material_parameters,
    )

    # 3. SciPy Cubic Interpolation
    scipy_time, scipy_std = benchmark(
        scipy_cubic_method,
        sampled_temperatures,
        cubic_interpolator,
    )

    # Accuracy: use SciPy cubic as reference (highest accuracy)
    reference = cubic_interpolator(sampled_temperatures)
    lookup_result = lookup_table_method(
        sampled_temperatures, measured_material_parameters,
    )
    numpy_result = numpy_interp_method(
        sampled_temperatures,
        measured_temperature_range,
        measured_material_parameters,
    )

    lookup_max_err = np.max(np.abs(lookup_result - reference))
    lookup_mean_err = np.mean(np.abs(lookup_result - reference))
    numpy_max_err = np.max(np.abs(numpy_result - reference))
    numpy_mean_err = np.mean(np.abs(numpy_result - reference))

    return (
        lookup_time, lookup_std,
        numpy_time, numpy_std,
        scipy_time, scipy_std,
        lookup_max_err, lookup_mean_err,
        numpy_max_err, numpy_mean_err,
    )
