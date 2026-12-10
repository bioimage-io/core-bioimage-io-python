from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, cast

import numpy as np
import pytest

from bioimageio.core.axis import AxisId, AxisSize
from bioimageio.core.block import (
    Block,
    apply_blockwise,
    get_chunk_shape,
    split_tensor_into_blocks,
)
from bioimageio.core.common import Halo, MemberId, PerMember
from bioimageio.core.tensor import Tensor


@pytest.mark.parametrize("pad_boundary", ["allow", True, False])
@pytest.mark.parametrize("halo", [0, 1])
def test_single_block_padding(pad_boundary: Literal["allow", True, False], halo: int):
    x = AxisId("x")
    tensor = Tensor(np.arange(10), dims=[x])
    blocks = split_tensor_into_blocks(
        tensor,
        block_shape={x: AxisSize(min=4, max=16, step=4)},
        halo={x: halo},
        pad_mode="edge",
        pad_boundary=pad_boundary,
    )
    assert blocks.shape == ((2,) if pad_boundary is False else (1,))
    for block in cast(Sequence[Block], blocks.flat):
        assert (block.outer_tensor.tagged_shape[x] - 4) % 4 == 0
        if pad_boundary is False:
            assert not block.padding
    if pad_boundary == "allow":
        np.testing.assert_array_equal(
            blocks[0].outer_tensor.to_numpy(), np.r_[np.arange(10), 9, 9]
        )


@pytest.mark.parametrize("pad_boundary", ["allow", True, False])
@pytest.mark.parametrize("mode", ["parallel", "sequential"])
@pytest.mark.parametrize("halo", [0, 1])
@pytest.mark.parametrize("length", [3, 10, 30])
def test_apply_blockwise_padding(
    pad_boundary: Literal["allow", True, False],
    mode: Literal["parallel", "sequential"],
    halo: int,
    length: int,
):
    if length == 3 and pad_boundary is False:
        pytest.skip("Input is smaller than the minimum valid block")
    x, member = AxisId("x"), MemberId("input")
    tensor = Tensor(np.arange(length), dims=[x])
    tensor.name = "calibrated input"
    tensor.set_physical_scale({x: 0.25})
    tensor.set_physical_scale_unit({x: "um"})
    calls: list[int] = []

    def identity(inputs: PerMember[Tensor]) -> PerMember[Tensor]:
        size = inputs[member].tagged_shape[x]
        assert 4 <= size <= 16 and (size - 4) % 4 == 0
        calls.append(size)
        return inputs

    outputs = apply_blockwise(
        identity,
        {member: tensor},
        block_shape={member: {x: AxisSize(min=4, max=16, step=4)}},
        chunk_shape={member: {x: length + (2 * halo if pad_boundary is True else 0)}},
        pad_mode="edge",
        pad_boundary=pad_boundary,
        input_halo={member: {x: Halo(halo, halo)}},
        output_halo={member: {x: Halo(halo, halo)}},
        get_output_shape=lambda shapes: shapes,
        blockwise_processing_mode=mode,
    )
    np.testing.assert_array_equal(outputs[member].to_numpy(), tensor.to_numpy())
    assert outputs[member].get_metadata() == tensor.get_metadata()
    if length <= 10 and pad_boundary is not False:
        assert len(calls) == 1


def test_single_block_respects_maximum():
    x = AxisId("x")
    blocks = split_tensor_into_blocks(
        Tensor(np.arange(10), dims=[x]),
        block_shape={x: AxisSize(min=4, max=10, step=4)},
        halo={},
        pad_mode="edge",
        pad_boundary="allow",
    )
    assert blocks.shape == (2,)
    assert all(
        block.outer_tensor.tagged_shape[x] <= 10
        for block in cast(Sequence[Block], blocks.flat)
    )


def test_apply_blockwise_pairs_image_and_box_prompts_by_batch():
    import dask.array as da
    from dask.delayed import delayed  # pyright: ignore[reportUnknownVariableType]

    # Match the diplomatic-bug input layouts and its data-dependent mask axis.
    batch, channel, y, x, objects = map(
        AxisId, ("batch", "channel", "y", "x", "object")
    )
    image, prompts, masks = map(MemberId, ("image", "box_prompts", "masks"))
    image_data = np.arange(24).reshape(2, 3, 2, 2)
    prompt_data = np.array([0, 100]).reshape(2, 1, 1)
    inputs = {
        image: Tensor(image_data, [batch, channel, y, x]),
        prompts: Tensor(prompt_data, [batch, objects, channel]),
    }

    def predict_masks(blocks: PerMember[Tensor]) -> PerMember[Tensor]:
        pixels = blocks[image].to_numpy()[:, None, :1]
        offsets = blocks[prompts].to_numpy()[:, :, :, None, None]
        prediction = da.from_delayed(
            delayed(np.add)(pixels, offsets),
            shape=(1, np.nan, 1, 2, 2),
            dtype=image_data.dtype,
        )
        return {masks: Tensor(prediction, [batch, objects, channel, y, x])}

    outputs = apply_blockwise(
        predict_masks,
        inputs,
        block_shape={m: {batch: 1} for m in inputs},
        chunk_shape={m: t.tagged_shape for m, t in inputs.items()},
        pad_mode="edge",
        input_halo={},
        output_halo={},
        get_output_shape=lambda shapes: {
            masks: {**shapes[image], objects: -1, channel: 1}
        },
    )

    np.testing.assert_array_equal(
        outputs[masks].to_numpy(),
        image_data[:, None, :1] + prompt_data[..., None, None],
    )


@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("pad_boundary", ["allow", True, False])
def test_padding_with_multiple_chunks_and_scaled_output(
    scale: int, pad_boundary: Literal["allow", True, False]
):
    x, y, member = AxisId("x"), AxisId("y"), MemberId("input")
    data = np.arange(300).reshape(10, 30)
    calls: list[tuple[int, int]] = []

    def repeat(inputs: PerMember[Tensor]) -> PerMember[Tensor]:
        tensor = inputs[member]
        calls.append((tensor.tagged_shape[x], tensor.tagged_shape[y]))
        assert all(4 <= s <= 16 and s % 4 == 0 for s in calls[-1])
        return {
            member: Tensor(np.repeat(tensor.to_numpy(), scale, axis=0), dims=[x, y])
        }

    result = apply_blockwise(
        repeat,
        {member: Tensor(data, dims=[x, y])},
        block_shape={member: {x: AxisSize(4, 16, 4), y: AxisSize(4, 16, 4)}},
        chunk_shape={member: {x: 12 if pad_boundary is True else 10, y: 18}},
        pad_mode={member: "edge"},
        pad_boundary=pad_boundary,
        input_halo={member: {x: Halo(1, 1), y: Halo(1, 1)}},
        output_halo={member: {x: Halo(scale, scale), y: Halo(1, 1)}},
        get_output_shape=lambda shapes: {
            member: {x: shapes[member][x] * scale, y: shapes[member][y]}
        },
    )
    np.testing.assert_array_equal(
        result[member].to_numpy(), np.repeat(data, scale, axis=0)
    )
    if pad_boundary is not False:
        assert all(sx == 12 for sx, _ in calls)


@pytest.mark.parametrize("block_size", [8, AxisSize(8, 16, 4)])
def test_boundary_padding_forbidden_for_small_tensor(block_size: int | AxisSize):
    x = AxisId("x")
    with pytest.raises(ValueError, match="larger than tensor"):
        _ = split_tensor_into_blocks(
            Tensor(np.arange(3), dims=[x]),
            block_shape={x: block_size},
            halo={},
            pad_mode="edge",
            pad_boundary=False,
        )


@pytest.mark.parametrize("mode", ["parallel", "sequential"])
@pytest.mark.parametrize("length", [2, 8, 10])
def test_unknown_axis_uses_single_input_block(
    mode: Literal["parallel", "sequential"], length: int
):
    z, x, member = AxisId("z"), AxisId("x"), MemberId("input")
    data = np.arange(length * 8).reshape(length, 8)
    calls: list[int] = []

    def identity(inputs: PerMember[Tensor]) -> PerMember[Tensor]:
        calls.append(inputs[member].tagged_shape[z])
        return inputs

    result = apply_blockwise(
        identity,
        {member: Tensor(data, dims=[z, x])},
        block_shape={member: {x: AxisSize(min=4, max=8, step=4)}},
        chunk_shape={member: {z: length, x: 8}},
        pad_mode="edge",
        pad_boundary="allow",
        input_halo={},
        output_halo={},
        # Like a 2D model, the shape callback does not know the extra axis.
        get_output_shape=lambda shapes: {member: {x: shapes[member][x]}},
        blockwise_processing_mode=mode,
    )
    np.testing.assert_array_equal(result[member].to_numpy(), data)
    assert calls == [length]


def test_chunk_shape_allows_different_fixed_axis_sizes():
    c, x = AxisId("c"), AxisId("x")
    inputs = {
        MemberId("image"): Tensor(np.empty((1, 8)), dims=[c, x]),
        MemberId("mask"): Tensor(np.empty((3, 8)), dims=[c, x]),
    }
    block_shape = {
        MemberId("image"): {c: 1, x: 4},
        MemberId("mask"): {c: 3, x: 4},
    }

    assert get_chunk_shape(inputs, block_shape, chunk_min_bytes=1) == block_shape


def _lazy_with_unknown_size(data: np.ndarray, unknown_axis: int, chunks: int) -> Tensor:
    """dask array backed tensor with unknown size (NaN) along `unknown_axis`."""
    import dask.array as da
    from dask.delayed import delayed  # pyright: ignore[reportUnknownVariableType]

    shape = tuple(np.nan if i == unknown_axis else s for i, s in enumerate(data.shape))
    array = da.from_delayed(delayed(lambda: data)(), shape=shape, dtype=data.dtype)
    known_axes = {i: chunks for i in range(data.ndim) if i != unknown_axis}
    return Tensor(
        cast(da.Array, array.rechunk(known_axes)), dims=[AxisId("y"), AxisId("x")]
    )


@pytest.mark.parametrize("mode", ["parallel", "sequential"])
@pytest.mark.parametrize("pad_boundary", ["allow", True, False])
def test_unknown_axis_size_is_not_split(
    mode: Literal["parallel", "sequential"],
    pad_boundary: Literal["allow", True, False],
):
    y, x, member = AxisId("y"), AxisId("x"), MemberId("input")
    data = np.arange(7 * 30).reshape(7, 30)
    calls: list[tuple[float, int]] = []

    def identity(inputs: PerMember[Tensor]) -> PerMember[Tensor]:
        t = inputs[member]
        calls.append((t.tagged_shape[y], t.tagged_shape[x]))
        return inputs

    result = apply_blockwise(
        identity,
        {member: _lazy_with_unknown_size(data, unknown_axis=0, chunks=8)},
        block_shape={member: {y: 4, x: 10}},  # y block size is ignored
        chunk_shape={member: {y: 4, x: 20}},
        pad_mode="edge",
        pad_boundary=pad_boundary,
        input_halo={member: {x: Halo(1, 1)}},
        output_halo={member: {x: Halo(1, 1)}},
        get_output_shape=lambda shapes: shapes,
        blockwise_processing_mode=mode,
    )
    out = result[member]
    assert np.isnan(out.tagged_shape[y])
    assert out.tagged_shape[x] == 30
    np.testing.assert_array_equal(out.to_numpy(), data)
    assert len(calls) > 1, "expected blocking along the known axis"
    assert all(np.isnan(sy) and sx == 10 for sy, sx in calls)


def test_halo_along_unknown_axis_size_is_rejected():
    y, x = AxisId("y"), AxisId("x")
    with pytest.raises(ValueError, match="halo along axes of unknown size"):
        _ = split_tensor_into_blocks(
            _lazy_with_unknown_size(np.zeros((4, 8)), unknown_axis=0, chunks=4),
            block_shape={x: 4},
            halo={y: Halo(1, 1)},
            pad_mode="edge",
        )


def test_blocks_keep_unknown_axis_size_explicit():
    y, x = AxisId("y"), AxisId("x")
    tensor = _lazy_with_unknown_size(np.zeros((5, 8)), unknown_axis=0, chunks=4)
    blocks = split_tensor_into_blocks(
        tensor,
        block_shape={y: 2, x: 6},  # y block size is ignored
        halo={x: Halo(1, 1)},
        pad_mode="edge",
    )
    assert blocks.shape == (1, 2)
    for block in cast(Sequence[Block], blocks.flat):
        assert np.isnan(block.full_shape[y]) and block.full_shape[x] == 8
        assert block.unknown_size_axes == {y}
        for s in (block.inner_slice[y], block.outer_slice[y]):
            assert s.start == 0 and np.isnan(s.stop)
        assert np.isnan(block.shape[y]) and block.shape[x] == 6
        assert y not in block.padding
        outer = block.outer_tensor
        assert np.isnan(outer.tagged_shape[y]) and outer.tagged_shape[x] == 6
        np.testing.assert_array_equal(outer.to_numpy(), np.zeros((5, 6)))


def test_get_output_shape_receives_unknown_axis_size():
    y, x, member = AxisId("y"), AxisId("x"), MemberId("input")
    data = np.arange(5 * 8).reshape(5, 8)
    valid_input_shapes: list[dict[AxisId, int]] = []

    def get_output_shape(
        shapes: PerMember[Mapping[AxisId, int]],
    ) -> PerMember[Mapping[AxisId, int]]:
        valid_input_shapes.append(dict(shapes[member]))
        return shapes

    result = apply_blockwise(
        lambda inputs: inputs,
        {member: _lazy_with_unknown_size(data, unknown_axis=0, chunks=8)},
        block_shape={member: {x: 4}},
        chunk_shape={member: {x: 4}},
        pad_mode="edge",
        input_halo={},
        output_halo={},
        get_output_shape=get_output_shape,
    )
    np.testing.assert_array_equal(result[member].to_numpy(), data)
    assert valid_input_shapes
    assert all(np.isnan(s[y]) and s[x] == 4 for s in valid_input_shapes)
