"""Rescale (resample) tensors to the physical pixel sizes of a model description and back.

A model description may specify the physical pixel size of its space and time axes
(`scale` and `unit`). If the physical pixel sizes of an input tensor are known
(`Tensor.get_physical_scale` and `Tensor.get_physical_scale_unit`),
the input can be rescaled to match the model's pixel sizes and the outputs can be
rescaled back to the original pixel sizes.

Rescaling is implemented blockwise with `skimage.transform.resize` (or
`skimage.transform.downscale_local_mean` for integer downscaling)
and works for numpy- and dask-backed tensors alike.
To compute the same result for any block layout, each rescaling factor is a fraction
`p/q` with a small denominator `q`. Blocks and their halos are multiples of `q` input
pixels, such that each block maps to a whole number of `p`-multiples of output pixels.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import chain
from typing import Any, Literal, TypeAlias, cast, get_args

import dask.array as da
import numpy as np
from dask.array.core import (
    normalize_chunks,  # pyright: ignore[reportUnknownVariableType]
)
from loguru import logger
from numpy.typing import NDArray

from bioimageio.spec.model import AnyModelDescr, v0_4, v0_5
from bioimageio.spec.model.v0_5 import SpaceUnit, TimeUnit

from .axis import AxisId, PerAxis
from .common import MemberId, PadMode, PadWidth, RescaleMode
from .sample import Sample
from .tensor import Tensor

__all__ = [
    "DEFAULT_RESCALE_ORDER",
    "DEFAULT_RESCALE_TOLERANCE",
    "MAX_AUTO_RESCALE_FACTOR",
    "SPACE_UNIT_IN_METER",
    "TIME_UNIT_IN_SECOND",
    "AxisRescaling",
    "PhysicalPixelSize",
    "RescaleMode",
    "SampleRescaling",
    "get_effective_rescale_factor",
    "get_physical_pixel_sizes",
    "get_unit",
    "plan_input_rescaling",
    "rescale_sample_inputs",
    "rescale_sample_outputs",
    "rescale_tensor",
]

DEFAULT_RESCALE_TOLERANCE = 0.05
"""Default relative tolerance of physical pixel size mismatches (5%)."""

DEFAULT_RESCALE_ORDER = 2
"""Default spline interpolation order for rescaling (non-nominal/ordinal) data."""

MAX_FACTOR_DENOMINATOR = 64
"""Maximum denominator `q` of a rescaling factor `p/q`.
Rescaling blocks and halos are multiples of `q` (input) pixels."""

FACTOR_ROUNDING_TOLERANCE = 1e-3
"""Relative deviation from the exact rescaling factor that we accept to find a
factor `p/q` with a small denominator `q`."""

MAX_AUTO_RESCALE_FACTOR = 32
"""In "auto" mode, inputs are not rescaled by factors larger than this
(or smaller than its inverse), as such pixel size mismatches likely stem from
wrong metadata, e.g. a default print resolution of 72 dpi in a TIFF file."""

_EXACT = 1e-6
"""Relative deviation considered to be numerical noise."""

# region units

SPACE_UNIT_IN_METER: Mapping[SpaceUnit, float] = {
    "attometer": 1e-18,
    "angstrom": 1e-10,
    "centimeter": 1e-2,
    "decimeter": 1e-1,
    "exameter": 1e18,
    "femtometer": 1e-15,
    "foot": 0.3048,
    "gigameter": 1e9,
    "hectometer": 1e2,
    "inch": 0.0254,
    "kilometer": 1e3,
    "megameter": 1e6,
    "meter": 1.0,
    "micrometer": 1e-6,
    "mile": 1609.344,
    "millimeter": 1e-3,
    "nanometer": 1e-9,
    "parsec": 3.0856775814913673e16,
    "petameter": 1e15,
    "picometer": 1e-12,
    "terameter": 1e12,
    "yard": 0.9144,
    "yoctometer": 1e-24,
    "yottameter": 1e24,
    "zeptometer": 1e-21,
    "zettameter": 1e21,
}
"""Length of each `SpaceUnit` in meter."""

TIME_UNIT_IN_SECOND: Mapping[TimeUnit, float] = {
    "attosecond": 1e-18,
    "centisecond": 1e-2,
    "day": 86400.0,
    "decisecond": 1e-1,
    "exasecond": 1e18,
    "femtosecond": 1e-15,
    "gigasecond": 1e9,
    "hectosecond": 1e2,
    "hour": 3600.0,
    "kilosecond": 1e3,
    "megasecond": 1e6,
    "microsecond": 1e-6,
    "millisecond": 1e-3,
    "minute": 60.0,
    "nanosecond": 1e-9,
    "petasecond": 1e15,
    "picosecond": 1e-12,
    "second": 1.0,
    "terasecond": 1e12,
    "yoctosecond": 1e-24,
    "yottasecond": 1e24,
    "zeptosecond": 1e-21,
    "zettasecond": 1e21,
}
"""Duration of each `TimeUnit` in seconds."""

_CASE_SENSITIVE_UNIT_ALIASES: Mapping[str, SpaceUnit | TimeUnit] = {
    # space
    "am": "attometer",
    "\u00c5": "angstrom",  # Å (latin capital letter A with ring above)
    "\u212b": "angstrom",  # Å (angstrom sign)
    "cm": "centimeter",
    "dm": "decimeter",
    "Em": "exameter",
    "fm": "femtometer",
    "ft": "foot",
    "Gm": "gigameter",
    "hm": "hectometer",
    "in": "inch",
    "km": "kilometer",
    "Mm": "megameter",
    "m": "meter",
    "um": "micrometer",
    "µm": "micrometer",  # micro sign
    "μm": "micrometer",  # greek small letter mu
    "mi": "mile",
    "mm": "millimeter",
    "nm": "nanometer",
    "pc": "parsec",
    "Pm": "petameter",
    "pm": "picometer",
    "Tm": "terameter",
    "yd": "yard",
    # time
    "as": "attosecond",
    "cs": "centisecond",
    "d": "day",
    "ds": "decisecond",
    "h": "hour",
    "hr": "hour",
    "ks": "kilosecond",
    "us": "microsecond",
    "µs": "microsecond",  # micro sign
    "μs": "microsecond",  # greek small letter mu
    "ms": "millisecond",
    "min": "minute",
    "ns": "nanosecond",
    "ps": "picosecond",
    "fs": "femtosecond",
    "s": "second",
    "sec": "second",
}

_LOWER_CASE_UNIT_ALIASES: Mapping[str, SpaceUnit | TimeUnit] = {
    "angström": "angstrom",
    "angstroem": "angstrom",
    "feet": "foot",
    "inches": "inch",
    "micron": "micrometer",
    "microns": "micrometer",
    "hrs": "hour",
    "mins": "minute",
    "msec": "millisecond",
    "secs": "second",
    "usec": "microsecond",
}

_KNOWN_UNITS: frozenset[str] = frozenset(get_args(SpaceUnit) + get_args(TimeUnit))


def get_unit(unit: str | None) -> SpaceUnit | TimeUnit | None:
    """Interpret a unit string as `SpaceUnit` or `TimeUnit`.

    Handles common abbreviations and spellings,
    e.g. 'um', 'µm', 'micron', 'micrometre', 'micrometers', 's', 'sec', 'ms', 'min'.

    Returns:
        The canonical unit or `None` if `unit` is empty or unknown.
    """
    if not unit:
        return None

    unit = unit.strip()
    if unit in _KNOWN_UNITS:
        return cast(SpaceUnit | TimeUnit, unit)

    if unit in _CASE_SENSITIVE_UNIT_ALIASES:
        return _CASE_SENSITIVE_UNIT_ALIASES[unit]

    lower = unit.lower().replace("metre", "meter")
    if lower in _KNOWN_UNITS:
        return cast(SpaceUnit | TimeUnit, lower)

    if lower in _LOWER_CASE_UNIT_ALIASES:
        return _LOWER_CASE_UNIT_ALIASES[lower]

    if lower.endswith("s") and lower[:-1] in _KNOWN_UNITS:  # plural
        return cast(SpaceUnit | TimeUnit, lower[:-1])

    return None


def _get_unit_kind_and_size(
    unit: SpaceUnit | TimeUnit,
) -> tuple[Literal["space", "time"], float]:
    if unit in SPACE_UNIT_IN_METER:
        return "space", SPACE_UNIT_IN_METER[unit]  # pyright: ignore[reportArgumentType]
    else:
        return "time", TIME_UNIT_IN_SECOND[unit]  # pyright: ignore[reportArgumentType]


def _convert(value: float, from_unit: SpaceUnit | TimeUnit, to_unit: str) -> float:
    """convert `value` from `from_unit` to `to_unit`"""
    canonical_to = get_unit(to_unit)
    if canonical_to is None:
        raise ValueError(f"Unknown unit '{to_unit}'")

    kind_from, size_from = _get_unit_kind_and_size(from_unit)
    kind_to, size_to = _get_unit_kind_and_size(canonical_to)
    if kind_from != kind_to:
        raise ValueError(f"Cannot convert {kind_from} unit to {kind_to} unit")

    return value * size_from / size_to


@dataclass(frozen=True)
class PhysicalPixelSize:
    """The physical size of a pixel along one axis, e.g. 0.5 micrometer."""

    value: float
    unit: SpaceUnit | TimeUnit
    original_unit: str
    """unit string as given in the tensor metadata (e.g. 'µm')"""


def get_physical_pixel_sizes(tensor: Tensor) -> dict[AxisId, PhysicalPixelSize]:
    """Return the known physical pixel sizes of `tensor`.

    An axis has a known physical pixel size if both its physical scale
    and its (interpretable) unit are set,
    see `Tensor.set_physical_scale` and `Tensor.set_physical_scale_unit`.
    """
    attrs = tensor.data.attrs
    scales = attrs.get("physical_scale")
    units = attrs.get("physical_scale_unit")
    if not isinstance(scales, Mapping) or not isinstance(units, Mapping):
        return {}

    scales = cast(Mapping[Any, Any], scales)
    units = cast(Mapping[Any, Any], units)
    ret: dict[AxisId, PhysicalPixelSize] = {}
    for a in tensor.dims:
        scale = scales.get(a)
        unit_str = units.get(a)
        if scale is None or not unit_str:
            continue

        try:
            value = float(scale)
        except (TypeError, ValueError):
            continue

        if not math.isfinite(value) or value <= 0:
            continue

        unit = get_unit(str(unit_str))
        if unit is None:
            logger.debug(
                "Ignoring unknown physical unit '{}' of axis '{}'", unit_str, a
            )
            continue

        ret[a] = PhysicalPixelSize(value=value, unit=unit, original_unit=str(unit_str))

    return ret


# endregion units

# region rescaling factors


def get_effective_rescale_factor(
    exact_factor: float, tolerance: float = DEFAULT_RESCALE_TOLERANCE
) -> Fraction:
    """Round a rescaling factor to a fraction with a small denominator.

    Args:
        exact_factor: The exact rescaling factor
            (new size = old size * factor; = old pixel size / new pixel size).
        tolerance: Relative tolerance for snapping to integer factors:
            - 1 (no rescaling) if `exact_factor` is within `tolerance` of 1
            - 1/k (downscaling by an integer k) or k (upscaling by an integer k)
              if `exact_factor` is within `tolerance` of it.

    Returns:
        A fraction `p/q` that is
        - an integer factor (or 1/k) within `tolerance` if there is one, otherwise
        - the fraction with the smallest denominator `q` (up to `MAX_FACTOR_DENOMINATOR`)
          that is within `FACTOR_ROUNDING_TOLERANCE` of `exact_factor`, otherwise
        - the closest fraction with a denominator up to `MAX_FACTOR_DENOMINATOR`.
    """
    if not math.isfinite(exact_factor) or exact_factor <= 0:
        raise ValueError(f"Invalid rescaling factor {exact_factor}")

    if abs(exact_factor - 1) <= tolerance:
        return Fraction(1)

    if exact_factor < 1:
        k = round(1 / exact_factor)
        if k >= 2 and abs(exact_factor * k - 1) <= tolerance:
            return Fraction(1, k)
    else:
        k = round(exact_factor)
        if k >= 2 and abs(exact_factor / k - 1) <= tolerance:
            return Fraction(k)

    for q in range(1, MAX_FACTOR_DENOMINATOR + 1):
        p = round(exact_factor * q)
        if p >= 1 and abs(p / q / exact_factor - 1) <= FACTOR_ROUNDING_TOLERANCE:
            return Fraction(p, q)

    ret = Fraction(exact_factor).limit_denominator(MAX_FACTOR_DENOMINATOR)
    if ret <= 0:
        ret = Fraction(1, MAX_FACTOR_DENOMINATOR)

    return ret


def _get_resize_halo(order: int, factor: Fraction) -> int:
    """Halo (in input pixels) to rescale blocks by `factor` such that the blocks
    stitched together equal the rescaled whole tensor.

    The halo accounts for
    - the Gaussian anti-aliasing filter when downscaling (truncated at 4 sigma),
    - the support of the interpolation spline, and
    - the (exponentially decaying) influence of the spline prefilter
      (below float32 precision).

    The returned halo is a multiple of the factor's denominator.
    """
    anti_aliasing_radius = 0
    if order > 0 and factor < 1:
        sigma = (1 / float(factor) - 1) / 2
        anti_aliasing_radius = int(4 * sigma + 0.5)

    prefilter_tail = {0: 0, 1: 0, 2: 10, 3: 13, 4: 16, 5: 20}[order]
    halo = anti_aliasing_radius + (order + 2) // 2 + prefilter_tail + 1
    q = factor.denominator
    return q * math.ceil(halo / q)


# endregion rescaling factors

# region array rescaling


Chunks: TypeAlias = tuple[tuple[int, ...], ...]


def _shape(array: da.Array) -> tuple[int, ...]:
    """shape of a dask array (of known size)"""
    return tuple(int(s) for s in array.shape)


def _chunks(array: da.Array) -> Chunks:
    return cast(Chunks, array.chunks)


def _dtype(array: da.Array) -> np.dtype[Any]:
    return cast(np.dtype[Any], array.dtype)


def _rechunk(array: da.Array, chunks: Chunks | Mapping[int, int]) -> da.Array:
    return cast(da.Array, array.rechunk(cast(Any, chunks)))


def _symmetric_indices(n: int, start: int, stop: int) -> NDArray[np.intp]:
    """indices into an axis of length `n` for the positions `start` to `stop`
    of its (half-sample) symmetric extension (like `numpy.pad(..., mode='symmetric')`)."""
    i = np.arange(start, stop) % (2 * n)
    return np.where(i < n, i, 2 * n - 1 - i)


def _pad_symmetric(array: da.Array, axis: int, left: int, right: int) -> da.Array:
    """Pad `array` symmetrically along `axis`.

    Note: unlike `dask.array.pad`, this supports pad widths larger than the axis size.
    """
    if left == 0 and right == 0:
        return array

    n = _shape(array)[axis]
    parts: list[da.Array] = []
    if left:
        parts.append(da.take(array, _symmetric_indices(n, -left, 0), axis=axis))

    parts.append(array)
    if right:
        parts.append(da.take(array, _symmetric_indices(n, n, n + right), axis=axis))

    return cast(da.Array, da.concatenate(parts, axis=axis))


def _get_block_size(
    chunks: tuple[int, ...], requested: int | None, q: int, halo: int
) -> int:
    """block size along an axis as multiple of `q`:
    the `requested` block size or the existing chunk size, at least `halo`"""
    size = requested if requested is not None else max(chunks)
    return q * math.ceil(max(size, halo, q) / q)


def _resize_block(
    block: NDArray[Any],
    *,
    factors: Mapping[int, Fraction],
    halo: Mapping[int, int],
    order: int,
    out_dtype: np.dtype[Any],
) -> NDArray[Any]:
    """resize `block` along `factors` axes and crop the (rescaled) `halo`"""
    from skimage.transform import (
        resize,  # pyright: ignore[reportUnknownVariableType]
    )

    axes = sorted(factors)
    n_other = block.ndim - len(axes)
    # move rescaled axes to the end and flatten the others
    moved = np.moveaxis(block, axes, list(range(n_other, block.ndim)))
    shape: tuple[int, ...] = moved.shape
    in_shape = shape[n_other:]
    out_shape = tuple(int(s * factors[a]) for s, a in zip(in_shape, axes))
    flat = moved.reshape((-1, *in_shape))
    anti_aliasing = order > 0 and any(factors[a] < 1 for a in axes)
    if flat.dtype == np.bool_:
        flat = flat.astype(np.uint8)

    n_flat = len(flat)
    out = np.empty((n_flat, *out_shape), dtype=out_dtype)
    for i in range(n_flat):
        out[i] = resize(
            flat[i],
            out_shape,
            order=order,
            mode="symmetric",
            clip=False,
            preserve_range=True,
            anti_aliasing=anti_aliasing,
        )

    out = out.reshape((*shape[:n_other], *out_shape))
    out = np.moveaxis(out, range(block.ndim - len(axes), block.ndim), axes)
    crop = tuple(
        slice(int(halo[i] * factors[i]), out.shape[i] - int(halo[i] * factors[i]))
        if i in factors
        else slice(None)
        for i in range(block.ndim)
    )
    return out[crop]


def _local_mean_block(
    block: NDArray[Any], *, factors: Sequence[int], out_dtype: np.dtype[Any]
) -> NDArray[Any]:
    from skimage.transform import (
        downscale_local_mean,  # pyright: ignore[reportUnknownVariableType]
    )

    downscaled = cast(NDArray[Any], downscale_local_mean(block, tuple(factors)))
    return np.asarray(downscaled, dtype=out_dtype)


def _downscale_local_mean(array: da.Array, factors: Mapping[int, int]) -> da.Array:
    """downscale `array` by integer `factors` (axis index to factor) blockwise by local averaging"""
    for a, k in factors.items():
        array = _pad_symmetric(array, a, 0, (-_shape(array)[a]) % k)

    # rechunk to multiples of the factors (other chunks are kept)
    array = _rechunk(
        array,
        {a: k * math.ceil(max(_chunks(array)[a]) / k) for a, k in factors.items()},
    )
    out_chunks = tuple(
        tuple(s // factors[i] for s in c) if i in factors else c
        for i, c in enumerate(_chunks(array))
    )
    dtype = np.dtype("float64")
    return cast(
        da.Array,
        da.map_blocks(
            _local_mean_block,
            array,
            factors=[factors.get(i, 1) for i in range(array.ndim)],
            out_dtype=dtype,
            dtype=dtype,
            chunks=out_chunks,
            meta=np.empty((0,) * array.ndim, dtype=dtype),
        ),
    )


def _resize(
    array: da.Array,
    factors: Mapping[int, Fraction],
    *,
    order: int,
    block_shape: Mapping[int, int],
) -> da.Array:
    """Rescale `array` blockwise by rational `factors` (axis index to factor).

    The array is extended symmetrically at the end to a multiple of each factor's
    denominator. The returned array is not cropped accordingly.
    """
    dtype = _dtype(array) if order == 0 else np.dtype("float64")
    halo = {a: _get_resize_halo(order, f) for a, f in factors.items()}
    padded = array
    chunks = _chunks(array)
    in_chunks: list[tuple[int, ...]] = []
    out_chunks: list[tuple[int, ...]] = []
    for a in range(array.ndim):
        if a not in factors:
            in_chunks.append(chunks[a])
            out_chunks.append(chunks[a])
            continue

        f = factors[a]
        q = f.denominator
        h = halo[a]
        size = _shape(array)[a]
        aligned_size = size + (-size) % q
        block_size = min(
            aligned_size, _get_block_size(chunks[a], block_shape.get(a), q, h)
        )
        n_blocks = math.ceil(aligned_size / block_size)
        sizes = [block_size] * (n_blocks - 1) + [
            aligned_size - block_size * (n_blocks - 1)
        ]
        out_chunks.append(tuple(int(s * f) for s in sizes))
        sizes[0] += h
        sizes[-1] += h
        in_chunks.append(tuple(sizes))
        padded = _pad_symmetric(padded, a, h, h + aligned_size - size)

    padded = _rechunk(padded, tuple(in_chunks))
    return cast(
        da.Array,
        da.map_overlap(
            _resize_block,
            padded,
            depth={a: h for a, h in halo.items()},
            boundary="none",
            trim=False,
            allow_rechunk=False,
            chunks=tuple(out_chunks),
            dtype=dtype,
            meta=np.empty((0,) * array.ndim, dtype=dtype),
            factors=factors,
            halo=halo,
            order=order,
            out_dtype=dtype,
        ),
    )


def _rescale_array(
    array: da.Array,
    factors: Mapping[int, Fraction],
    *,
    order: int,
    sizes: Mapping[int, int],
    block_shape: Mapping[int, int],
) -> da.Array:
    """rescale `array` by `factors` (axis index to factor) and crop it to `sizes`"""
    remaining = dict(factors)
    if order > 0:
        integer_downscaling = {
            a: f.denominator
            for a, f in factors.items()
            if f.numerator == 1 and f.denominator > 1
        }
        if integer_downscaling:
            array = _downscale_local_mean(array, integer_downscaling)
            for a in integer_downscaling:
                del remaining[a]

    if remaining:
        array = _resize(array, remaining, order=order, block_shape=block_shape)

    crop = tuple(
        slice(0, sizes[a]) if a in sizes else slice(None) for a in range(array.ndim)
    )
    return cast(da.Array, array[crop])


ValueRange: TypeAlias = tuple[float | None, float | None]


def rescale_tensor(
    tensor: Tensor,
    factors: PerAxis[Fraction | int],
    *,
    order: int | Sequence[int] = DEFAULT_RESCALE_ORDER,
    sizes: PerAxis[int] | None = None,
    value_range: ValueRange | Sequence[ValueRange] | None = None,
    block_shape: PerAxis[int] | None = None,
) -> Tensor:
    """Rescale (zoom) `tensor` along some axes by rational `factors`.

    The data is resampled blockwise with `skimage.transform.resize`
    (symmetric boundary extension, anti-aliasing when downscaling with `order > 0`)
    or with `skimage.transform.downscale_local_mean` for integer downscaling
    (factors 1/k) with `order > 0`.
    The output does not depend on the block layout.
    Output pixel `j` is centered at input coordinate `(j + 0.5) / factor - 0.5`.

    Args:
        tensor: The tensor to rescale (numpy- or dask-backed).
        factors: Rescaling factor per axis (new size = old size * factor).
        order: The spline interpolation order (0-5), optionally per channel.
            Order 0 (nearest neighbor) is used for boolean tensors.
        sizes: Sizes of the rescaled axes (default: `ceil(old size * factor)`).
            Must not be larger than `old size * factor` with the old size
            rounded up to a multiple of `q` for a factor `p/q`.
        value_range: (minimum, maximum) values (optionally per channel)
            to clip the rescaled data to.
            Integer data is additionally clipped to the limits of its data type.
        block_shape: Rescaling block shape (in input pixels) to rescale large tensors
            blockwise; is rounded up to multiples of each factor's denominator.
            Defaults to the chunk shape of a dask-backed tensor.

    Returns:
        The rescaled tensor of the same data type as `tensor`,
        backed by a numpy array if `tensor` is backed by a numpy array.
        Physical scales of rescaled axes are divided by their factors
        and `Tensor.padding` is rescaled.
    """
    factors = {a: Fraction(f) for a, f in factors.items() if f != 1}
    if unknown := [a for a in factors if a not in tensor.dims]:
        raise ValueError(f"Cannot rescale axes {unknown} not in {tensor.dims}")

    if invalid := {a: f for a, f in factors.items() if f <= 0}:
        raise ValueError(f"Invalid rescaling factors {invalid}")

    if unknown_size := [a for a in factors if math.isnan(tensor.sizes[a])]:
        raise ValueError(f"Cannot rescale axes {unknown_size} of unknown size")

    if not factors:
        return tensor

    sizes = {a: s for a, s in (sizes or {}).items() if a in factors}
    for a, f in factors.items():
        old = tensor.sizes[a]
        _ = sizes.setdefault(a, math.ceil(old * f))
        max_size = int((old + (-old) % f.denominator) * f)
        if not 0 < sizes[a] <= max_size:
            raise ValueError(
                f"Invalid size {sizes[a]} for axis '{a}' rescaled from {old} by {f}"
            )

    dims = tensor.dims
    dtype = np.dtype(tensor.dtype)
    if dtype == np.bool_:
        order = 0

    channel_axis = dims.index(AxisId("channel")) if AxisId("channel") in dims else None
    if isinstance(order, int):
        orders = None
    else:
        orders = list(order)
        if channel_axis is None or len(orders) != tensor.sizes[AxisId("channel")]:
            raise ValueError(
                f"Expected one interpolation order per channel, but got {orders}"
            )

        if len(set(orders)) == 1:
            order = orders[0]
            orders = None

    is_lazy = isinstance(tensor.data.data, da.Array)
    if is_lazy:
        array = cast(da.Array, tensor.data.data)
    else:
        chunks = cast(
            Any,  # dask annotates `chunks` too narrowly
            normalize_chunks(
                "auto", tensor.shape, limit=64 * 1024**2, dtype=np.float64
            ),
        )
        array = cast(da.Array, da.from_array(tensor.data.data, chunks=chunks))

    if channel_axis is not None:
        array = _rechunk(array, {channel_axis: -1})

    axis_factors = {dims.index(a): f for a, f in factors.items()}
    axis_sizes = {dims.index(a): s for a, s in sizes.items()}
    axis_block_shape = {
        dims.index(a): s for a, s in (block_shape or {}).items() if a in dims
    }
    if orders is None:
        assert isinstance(order, int)
        rescaled = _rescale_array(
            array,
            axis_factors,
            order=order,
            sizes=axis_sizes,
            block_shape=axis_block_shape,
        )
    else:
        assert channel_axis is not None
        rescaled = cast(
            da.Array,
            da.concatenate(
                [
                    _rescale_array(
                        cast(da.Array, da.take(array, [c], axis=channel_axis)),
                        axis_factors,
                        order=o,
                        sizes=axis_sizes,
                        block_shape=axis_block_shape,
                    ).astype(np.float64)
                    for c, o in enumerate(orders)
                ],
                axis=channel_axis,
            ),
        )

    rescaled = _clip_and_cast(rescaled, dtype, value_range, channel_axis)
    data = rescaled if is_lazy else cast(NDArray[Any], rescaled.compute())
    ret = Tensor(data, dims=dims)
    ret.data.attrs.update(
        {
            k: v
            for k, v in tensor.data.attrs.items()
            if k not in ("physical_scale", "padding")
        }
    )
    _set_rescaled_physical_scale(ret, tensor, factors)
    ret.padding = _get_rescaled_padding(tensor, factors, sizes)
    if (idx := tensor.batch_multi_index) is not None:
        ret = ret.assign_batch_multi_index(idx)

    return ret


def _clip_and_cast(
    array: da.Array,
    dtype: np.dtype[Any],
    value_range: ValueRange | Sequence[ValueRange] | None,
    channel_axis: int | None,
) -> da.Array:
    if _dtype(array) == dtype and value_range is None:
        return array

    if value_range is not None and np.issubdtype(_dtype(array), np.number):
        if (
            len(value_range) == 2
            and not isinstance(value_range[0], tuple)
            and not isinstance(value_range[1], tuple)
        ):
            lo, hi = cast(ValueRange, value_range)
            lower = -np.inf if lo is None else lo
            upper = np.inf if hi is None else hi
        else:
            ranges = cast(Sequence[ValueRange], value_range)
            if channel_axis is None:
                raise ValueError("Value range per channel requires a channel axis")

            shape = [1] * array.ndim
            shape[channel_axis] = len(ranges)
            lower = np.array(
                [-np.inf if r[0] is None else r[0] for r in ranges]
            ).reshape(shape)
            upper = np.array(
                [np.inf if r[1] is None else r[1] for r in ranges]
            ).reshape(shape)

        array = cast(da.Array, da.clip(array, lower, upper))

    if np.issubdtype(dtype, np.integer) and not np.issubdtype(
        _dtype(array), np.integer
    ):
        info = np.iinfo(dtype)
        array = cast(da.Array, da.clip(da.rint(array), info.min, info.max))
    elif dtype == np.bool_ and _dtype(array) != np.bool_:
        array = cast(da.Array, array > 0.5)

    return cast(da.Array, array.astype(dtype))


def _set_rescaled_physical_scale(
    rescaled: Tensor, original: Tensor, factors: Mapping[AxisId, Fraction]
):
    scales = original.data.attrs.get("physical_scale")
    if not isinstance(scales, Mapping):
        return

    scales = cast(Mapping[Any, Any], scales)
    rescaled.set_physical_scale(
        {
            a: (
                None
                if (s := scales.get(a)) is None
                else float(s) / float(factors[a])
                if a in factors
                else float(s)
            )
            for a in rescaled.dims
        }
    )


def _get_rescaled_padding(
    original: Tensor, factors: Mapping[AxisId, Fraction], sizes: Mapping[AxisId, int]
) -> dict[AxisId, PadWidth]:
    """Padding after rescaling: Any pixel derived from padding counts as padding."""
    padding = dict(original.padding)
    for a, f in factors.items():
        if (p := padding.get(a)) is None:
            continue

        old = original.sizes[a]
        new = sizes[a]
        left = min(new, math.ceil(p.left * f))
        right = max(0, new - math.floor((old - p.right) * f))
        right = min(right, new - left)
        padding[a] = PadWidth(left, right)

    return padding


# endregion array rescaling

# region sample rescaling


@dataclass(frozen=True)
class AxisRescaling:
    """Rescaling of an input tensor axis from its original pixel size
    to the pixel size of the model."""

    factor: Fraction
    """The applied rescaling factor (new size = original size * factor)."""

    exact_factor: float
    """The exact rescaling factor (original pixel size / model pixel size)."""

    original_size: int
    """size of the axis before rescaling"""

    rescaled_size: int
    """size of the axis after rescaling, `ceil(original_size * factor)`,
    not including `valid_size_padding`"""

    valid_size_padding: int
    """padding added at the end to reach a valid model input size"""

    original_pixel_size: float
    """The original physical pixel size (in `unit`)."""

    unit: SpaceUnit | TimeUnit
    """The model's unit of this axis"""

    original_unit: str
    """The unit string of the original tensor"""

    @property
    def rescaled_pixel_size(self) -> float:
        """The physical pixel size after rescaling (in `unit`)."""
        return self.original_pixel_size / float(self.factor)


@dataclass(frozen=True)
class SampleRescaling:
    """Describes how the inputs of a sample were rescaled, to rescale outputs accordingly."""

    mode: RescaleMode
    order: int
    """spline interpolation order (for non-nominal/ordinal data)"""

    inputs: Mapping[MemberId, Mapping[AxisId, AxisRescaling]]
    """The rescaled input axes (only axes with a factor other than 1)."""

    @property
    def rescale_outputs(self) -> bool:
        """`True` if outputs should be rescaled back."""
        return bool(self.inputs) and self.mode in ("auto", "inputs-and-outputs")


def plan_input_rescaling(
    model: AnyModelDescr,
    sample: Sample,
    *,
    mode: RescaleMode = "auto",
    tolerance: float = DEFAULT_RESCALE_TOLERANCE,
    order: int = DEFAULT_RESCALE_ORDER,
) -> SampleRescaling:
    """Determine how to rescale the inputs of `sample` to the pixel sizes of `model`.

    Only space and time axes of model inputs with a `unit` are considered.
    The input tensors need to specify their physical pixel sizes
    (see `get_physical_pixel_sizes`).
    In "auto" mode, axes are skipped (with a warning) if their rescaling factor
    exceeds `MAX_AUTO_RESCALE_FACTOR` (or its inverse).

    Args:
        model: The model description.
        sample: The input sample.
        mode: see `RescaleMode`
        tolerance: Relative tolerance of a pixel size mismatch
            (see `get_effective_rescale_factor`).
        order: spline interpolation order for continuous data

    Raises:
        ValueError: If `mode` is "only-inputs" or "inputs-and-outputs" and
            physical pixel sizes are missing for a non-singleton space or time axis.
    """
    if tolerance < 0:
        raise ValueError(f"Invalid rescale tolerance {tolerance}")

    if order not in range(6):
        raise ValueError(f"Invalid interpolation order {order} (expected 0-5)")

    plan: dict[MemberId, dict[AxisId, AxisRescaling]] = {}
    if mode == "none":
        return SampleRescaling(mode=mode, order=order, inputs=plan)

    if isinstance(model, v0_4.ModelDescr):
        if mode != "auto":
            raise ValueError(
                f"Rescaling (rescale='{mode}') requires a model description of"
                + " format version 0.5 or later with units for space and time axes."
            )
        return SampleRescaling(mode=mode, order=order, inputs=plan)

    missing: list[str] = []
    for ipt in model.inputs:
        if (tensor := sample.members.get(ipt.id)) is None:
            continue

        pixel_sizes = get_physical_pixel_sizes(tensor)
        for axis in ipt.axes:
            if not isinstance(axis, (v0_5.SpaceInputAxis, v0_5.TimeInputAxis)):
                continue

            if axis.id not in tensor.dims or (size := tensor.sizes[axis.id]) <= 1:
                continue  # nothing to rescale

            where = f"'{ipt.id}.{axis.id}'"
            if math.isnan(size):
                missing.append(f"{where}: unknown size")
                continue

            if axis.unit is None:
                missing.append(f"{where}: no unit specified by the model")
                continue

            if (pixel_size := pixel_sizes.get(axis.id)) is None:
                missing.append(f"{where}: unknown physical pixel size")
                continue

            try:
                data_pixel_size = _convert(pixel_size.value, pixel_size.unit, axis.unit)
            except ValueError as e:
                missing.append(f"{where}: {e}")
                continue

            exact = data_pixel_size / axis.scale
            if mode == "auto" and not (
                1 / MAX_AUTO_RESCALE_FACTOR <= exact <= MAX_AUTO_RESCALE_FACTOR
            ):
                logger.warning(
                    "Not rescaling {} from {} {} to the model's pixel size of {} {}"
                    + " (factor {:.4g}), because the pixel size is likely wrong."
                    + " Use `rescale='only-inputs'` or `rescale='inputs-and-outputs'`"
                    + " to rescale anyway.",
                    where,
                    pixel_size.value,
                    pixel_size.original_unit,
                    axis.scale,
                    axis.unit,
                    exact,
                )
                missing.append(f"{where}: implausible pixel size")
                continue

            factor = get_effective_rescale_factor(exact, tolerance)
            if factor == 1:
                logger.debug(
                    "Not rescaling {} ({} {}) to model pixel size {} {} (within tolerance {})",
                    where,
                    data_pixel_size,
                    axis.unit,
                    axis.scale,
                    axis.unit,
                    tolerance,
                )
                continue

            _log_factor(where, exact, factor, tolerance)
            rescaled_size = math.ceil(size * factor)
            plan.setdefault(ipt.id, {})[axis.id] = AxisRescaling(
                factor=factor,
                exact_factor=exact,
                original_size=int(size),
                rescaled_size=rescaled_size,
                valid_size_padding=_get_valid_size_padding(axis, rescaled_size),
                original_pixel_size=data_pixel_size,
                unit=axis.unit,
                original_unit=pixel_size.original_unit,
            )

    if missing:
        msg = "Missing metadata to rescale " + "; ".join(missing)
        if mode != "auto":
            raise ValueError(f"{msg} (rescale='{mode}')")
        elif plan:
            logger.warning("Rescaling only some axes. {}", msg)
        else:
            logger.debug(msg)

    return SampleRescaling(mode=mode, order=order, inputs=plan)


def _log_factor(where: str, exact: float, factor: Fraction, tolerance: float):
    deviation = float(factor) / exact - 1
    if abs(deviation) <= _EXACT:
        logger.info("Rescaling {} by {}", where, factor)
    elif factor.numerator == 1 or factor.denominator == 1:
        logger.info(
            "Rescaling {} by {} instead of {:.6g}"
            + " (integer factor within tolerance {:.3g}: {:+.3%} pixel size deviation)",
            where,
            factor,
            exact,
            tolerance,
            -deviation,
        )
    else:
        logger.warning(
            "Rescaling {} by {} instead of {:.6g} ({:+.3%} pixel size deviation)"
            + " to allow for blockwise rescaling with blocks of multiples of {} pixels",
            where,
            factor,
            exact,
            -deviation,
            factor.denominator,
        )


def _get_valid_size_padding(
    axis: v0_5.SpaceInputAxis | v0_5.TimeInputAxis, size: int
) -> int:
    if isinstance(axis.size, v0_5.ParameterizedSize):
        n = max(0, axis.size.get_n(size))
        return axis.size.get_size(n) - size
    elif isinstance(axis.size, int):
        return max(0, axis.size - size)
    else:
        return 0


def _get_interpolation_orders(
    descr: v0_5.InputTensorDescr | v0_5.OutputTensorDescr, tensor: Tensor, order: int
) -> int | list[int]:
    """spline interpolation order(s), 0 for nominal/ordinal (or boolean) data"""
    if tensor.dtype == "bool":
        return 0

    data = descr.data
    if isinstance(
        data, (v0_5.NominalOrOrdinalDataDescr, v0_5.IntervalOrRatioDataDescr)
    ):
        return 0 if isinstance(data, v0_5.NominalOrOrdinalDataDescr) else order

    orders = [
        0 if isinstance(d, v0_5.NominalOrOrdinalDataDescr) else order for d in data
    ]
    if len(set(orders)) == 1:
        return orders[0]
    elif len(orders) != tensor.sizes.get(AxisId("channel")):
        # data description does not match channels, e.g. after postprocessing
        return 0 if 0 in orders else order
    else:
        return orders


def _get_value_range(
    descr: v0_5.InputTensorDescr | v0_5.OutputTensorDescr, tensor: Tensor
) -> ValueRange | list[ValueRange] | None:
    def get_range(
        d: v0_5.NominalOrOrdinalDataDescr | v0_5.IntervalOrRatioDataDescr,
    ) -> ValueRange:
        if isinstance(d, v0_5.IntervalOrRatioDataDescr):
            return d.range
        else:
            return (None, None)  # nearest neighbor interpolation preserves values

    data = descr.data
    if isinstance(
        data, (v0_5.NominalOrOrdinalDataDescr, v0_5.IntervalOrRatioDataDescr)
    ):
        ret = get_range(data)
        return None if ret == (None, None) else ret

    ranges = [get_range(d) for d in data]
    if all(r == (None, None) for r in ranges) or len(ranges) != tensor.sizes.get(
        AxisId("channel")
    ):
        return None
    else:
        return ranges


def rescale_sample_inputs(
    model: AnyModelDescr,
    sample: Sample,
    rescaling: SampleRescaling,
) -> None:
    """Rescale the inputs of `sample` in-place according to `rescaling`
    (see `plan_input_rescaling`).

    Rescaled axes are padded at the end to the next valid input size of the model
    (recorded in `Tensor.padding`).
    The physical scale and unit of rescaled axes are set to the model's.
    """
    if not rescaling.inputs:
        return

    assert isinstance(model, v0_5.ModelDescr)
    descrs = {ipt.id: ipt for ipt in model.inputs}
    for m, axes in rescaling.inputs.items():
        tensor = sample.members[m]
        descr = descrs[m]
        rescaled = rescale_tensor(
            tensor,
            {a: r.factor for a, r in axes.items()},
            order=_get_interpolation_orders(descr, tensor, rescaling.order),
            sizes={a: r.rescaled_size for a, r in axes.items()},
            value_range=_get_value_range(descr, tensor),
        )
        _set_physical_pixel_sizes(
            rescaled,
            {a: (r.rescaled_pixel_size, r.unit) for a, r in axes.items()},
        )
        if valid_size_padding := {
            a: PadWidth(0, r.valid_size_padding)
            for a, r in axes.items()
            if r.valid_size_padding
        }:
            pad_mode: PadMode = descr.pad or v0_5.SymmetricPadding()
            rescaled = rescaled.pad(valid_size_padding, mode=pad_mode)

        sample.members[m] = rescaled


def _set_physical_pixel_sizes(
    tensor: Tensor, pixel_sizes: Mapping[AxisId, tuple[float, str]]
) -> None:
    attrs = tensor.data.attrs
    scales = cast(Mapping[AxisId, float], attrs.get("physical_scale") or {})
    units = cast(Mapping[AxisId, str], attrs.get("physical_scale_unit") or {})
    tensor.set_physical_scale(
        {
            a: (pixel_sizes[a][0] if a in pixel_sizes else scales.get(a))
            for a in tensor.dims
        }
    )
    tensor.set_physical_scale_unit(
        {
            a: (pixel_sizes[a][1] if a in pixel_sizes else units.get(a))
            for a in tensor.dims
        }
    )


@dataclass(frozen=True)
class _InputReference:
    member: MemberId
    axis: AxisId
    ratio: Fraction
    """output size ≈ input size * ratio (without offsets)"""


def _get_input_reference(
    model: v0_5.ModelDescr,
    output: v0_5.OutputTensorDescr,
    axis: v0_5.OutputAxis,
) -> _InputReference | None:
    """Find the input axis that determines the size of an output axis."""
    all_axes = {
        (t.id, a.id): a for t in chain(model.inputs, model.outputs) for a in t.axes
    }
    input_ids = {t.id for t in model.inputs}
    current: v0_5.InputAxis | v0_5.OutputAxis = axis
    ratio = Fraction(1)
    seen: set[tuple[MemberId, AxisId]] = set()
    while isinstance(size := current.size, v0_5.SizeReference):
        key = (size.tensor_id, size.axis_id)
        if key in seen or key not in all_axes:
            return None

        seen.add(key)
        ref = all_axes[key]
        ratio *= Fraction(ref.scale) / Fraction(current.scale)
        if size.tensor_id in input_ids:
            return _InputReference(member=key[0], axis=key[1], ratio=ratio)

        current = ref

    if isinstance(axis.size, int):
        # a fixed output size equal to a fixed input size is likely intended to
        # reference that input axis (see `bioimageio.core.digest_spec.get_block_transform`)
        candidates = [
            (ipt.id, ia.id)
            for ipt in model.inputs
            for ia in ipt.axes
            if ia.type == axis.type
            and ia.id == axis.id
            and ia.size == axis.size
            and ia.scale == axis.scale
            and ia.unit == axis.unit
        ]
        if len(candidates) == 1:
            return _InputReference(
                member=candidates[0][0], axis=candidates[0][1], ratio=Fraction(1)
            )

    return None


def rescale_sample_outputs(
    model: AnyModelDescr,
    sample: Sample,
    rescaling: SampleRescaling,
) -> None:
    """Rescale the outputs of `sample` in-place to the original resolution of the inputs.

    An output axis is rescaled by the inverse factor of the input axis its size
    references (directly or via other output axes).
    The rescaled size is the size the output would have for the original input,
    the physical pixel sizes are set accordingly.

    If outputs are not to be rescaled (`rescaling.mode == "only-inputs"`)
    only output regions corresponding to the input's valid size padding are cropped.

    Raises:
        ValueError: If `rescaling.mode` is "inputs-and-outputs" and a non-singleton
            space or time axis of a rescaled output cannot be related to an input axis.
    """
    if not rescaling.inputs:
        return

    assert isinstance(model, v0_5.ModelDescr)
    unrelated: list[str] = []
    for out in model.outputs:
        if (tensor := sample.members.get(out.id)) is None:
            continue

        factors: dict[AxisId, Fraction] = {}
        sizes: dict[AxisId, int] = {}
        pixel_sizes: dict[AxisId, tuple[float, str]] = {}
        crop: dict[AxisId, int] = {}
        for axis in out.axes:
            if axis.type not in ("space", "time") or axis.id not in tensor.dims:
                continue

            size = tensor.sizes[axis.id]
            ref = _get_input_reference(model, out, axis)
            r = (
                None
                if ref is None
                else rescaling.inputs.get(ref.member, {}).get(ref.axis)
            )
            if ref is None or r is None:
                if ref is None and size > 1:
                    unrelated.append(f"'{out.id}.{axis.id}'")
                continue

            if math.isnan(size):
                logger.warning(
                    "Cannot rescale output axis '{}.{}' of unknown size",
                    out.id,
                    axis.id,
                )
                continue

            # output pixels that correspond to the rounding up of the rescaled input
            # size and to its valid size padding
            excess = (
                Fraction(r.rescaled_size)
                - r.original_size * r.factor
                + r.valid_size_padding
            ) * ref.ratio
            if rescaling.rescale_outputs:
                factors[axis.id] = 1 / r.factor
                sizes[axis.id] = max(1, round((size - excess) / r.factor))
                pixel_size = r.original_pixel_size / float(ref.ratio)
                try:
                    pixel_sizes[axis.id] = (
                        _convert(pixel_size, r.unit, r.original_unit),
                        r.original_unit,
                    )
                except ValueError:
                    pixel_sizes[axis.id] = (pixel_size, r.unit)
            elif r.valid_size_padding:
                crop[axis.id] = max(1, size - round(r.valid_size_padding * ref.ratio))

        if crop:
            tensor = tensor[{a: slice(0, s) for a, s in crop.items()}]

        if factors:
            tensor = rescale_tensor(
                tensor,
                factors,
                order=_get_interpolation_orders(out, tensor, rescaling.order),
                sizes=sizes,
                value_range=_get_value_range(out, tensor),
            )
            _set_physical_pixel_sizes(tensor, pixel_sizes)

        sample.members[out.id] = tensor

    if unrelated and rescaling.rescale_outputs:
        msg = (
            "Output axes "
            + ", ".join(unrelated)
            + " are not rescaled, because their size does not reference an input axis."
        )
        if rescaling.mode == "inputs-and-outputs":
            raise ValueError(msg)
        else:
            logger.warning(msg)


# endregion sample rescaling
