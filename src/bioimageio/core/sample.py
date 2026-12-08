from __future__ import annotations

import collections.abc
import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Literal,
)

import xarray as xr
from loguru import logger
from typing_extensions import Self, assert_never

from ._utils.resolve_per_member_key import resolve_per_member_var
from .axis import AxisId, PerAxis
from .common import (
    MemberId,
    PadMode,
    PadWidth,
    PadWidthLike,
    PerMember,
    SampleId,
    SliceInfo,
)
from .stat_measures import Stat
from .tensor import Tensor

if TYPE_CHECKING:
    from ._op_base import Operator


@dataclass
class Sample:
    """A dataset sample.

    A `Sample` has `members`, which allows to combine multiple tensors into a single
    sample.
    For example a `Sample` from a dataset with masked images may contain a
    `MemberId("raw")` and `MemberId("mask")` image.
    """

    id: SampleId
    """Identifies the `Sample` within the dataset -- typically a number or a string."""

    members: dict[MemberId, Tensor]
    """The sample's tensors"""

    stat: Stat
    """Sample and dataset statistics"""

    applied_ops: tuple[Operator, ...] = ()
    """Operators applied to this sample, in order.

    Notes:
      - Any direct modifications of member tensors or the sample's stats are not recorded here.
      - Serialized statistics updaters retain their configuration but not calculator state;
        restored updaters are references and cannot be called.
    """

    def __getitem__(
        self,
        key: PerMember[PerAxis[SliceInfo | slice | int] | Tensor | xr.DataArray]
        | PerAxis[SliceInfo | slice | int]
        | Tensor
        | xr.DataArray,
    ) -> Self:
        per_member_key = resolve_per_member_var(
            key,
            valid_per_member_types=(
                SliceInfo,
                slice,
                int,
                Tensor,
                xr.DataArray,
            ),
            valid_per_axis_types=(SliceInfo, slice, int),
            members=self.members,
        )

        return self.__class__(
            members={
                m: t[per_member_key[m]]
                for m, t in self.members.items()
                if m in per_member_key
            },
            stat=self.stat,
            id=self.id,
            applied_ops=self.applied_ops,
        )

    def __postinit__(self):
        # default tensor names to member ids
        for m, t in self.members.items():
            if t.name is None:
                t.name = str(m)

    @property
    def shape(self) -> PerMember[PerAxis[int]]:
        return {tid: t.sizes for tid, t in self.members.items()}

    @property
    def padding(self) -> PerMember[PerAxis[PadWidth]]:
        """`Tensor.padding` of each member (members without padding are omitted)."""
        return {m: p for m, t in self.members.items() if (p := t.padding)}

    def as_numpy(self) -> Self:
        """Return sample as a new sample with all members converted to numpy arrays."""
        return self.__class__(
            members={m: t.as_numpy() for m, t in self.members.items()},
            stat={
                k: v.as_numpy() if isinstance(v, Tensor) else v
                for k, v in self.stat.items()
            },
            id=self.id,
            applied_ops=self.applied_ops,
        )

    def as_dask(self) -> Self:
        """Return sample as a new sample with all members converted to dask arrays."""
        return self.__class__(
            members={m: t.as_dask() for m, t in self.members.items()},
            stat={
                k: v.as_dask() if isinstance(v, Tensor) else v
                for k, v in self.stat.items()
            },
            id=self.id,
            applied_ops=self.applied_ops,
        )

    def pad(
        self,
        pad_width: PerMember[PerAxis[int | PadWidthLike]],
        mode: PerMember[PadMode] | PadMode,
    ) -> Self:
        """Convenience method to pad sample members (see `Tensor.pad`)."""
        default_mode = "symmetric"
        if isinstance(mode, collections.abc.Mapping):
            mode_per_member = mode
        else:
            mode_per_member: Mapping[MemberId, PadMode] = {}
            default_mode = mode

        return self.__class__(
            members={
                m: t.pad(
                    pad_width=pad_width.get(m, {}),
                    mode=mode_per_member.get(m, default_mode),
                )
                for m, t in self.members.items()
            },
            stat=self.stat,
            id=self.id,
            applied_ops=self.applied_ops,
        )

    def crop_padding(self) -> Self:
        """Convenience method to crop the padding of all sample members (see `Tensor.crop_padding`).

        The returned sample shares `stat` with this sample.
        """
        return self.__class__(
            members={m: t.crop_padding() for m, t in self.members.items()},
            stat=self.stat,
            id=self.id,
            applied_ops=self.applied_ops,
        )

    def unstack_batch_multi_index(
        self,
        *,
        errors: Literal["raise", "warn", "ignore"] = "raise",
        unstacked_dim_order: PerMember[Sequence[AxisId]] | None = None,
    ) -> Self:
        """Unstack the batch multi-index of all sample members.

        Args:
            errors: Whether to raise an error if a member does not have a batch multi-index. Default is "raise".

        Returns:
            A new `Sample` with unstacked batch multi-index for all members.
        """
        if (
            len(
                no_batch := [
                    m for m, t in self.members.items() if AxisId("batch") not in t.dims
                ]
            )
            == len(self.members)
            and errors != "ignore"
        ):
            error_msg = f"No member has a batch dimension: {no_batch}"
            if errors == "raise":
                raise ValueError(error_msg)
            elif errors == "warn":
                logger.warning(error_msg)
            else:
                assert_never(errors)

        members = {
            m: t
            if AxisId("batch") not in t.dims
            else t.unstack_batch_multi_index(
                errors=errors,
                unstacked_dim_order=unstacked_dim_order[m]
                if unstacked_dim_order is not None
                else None,
            )
            for m, t in self.members.items()
        }
        if (
            len(
                batch_lengths := {
                    t.sizes.get(AxisId("batch"))
                    for t in members.values()
                    if AxisId("batch") in t.dims
                }
            )
            > 1
        ):
            raise ValueError(
                f"Different batch lengths after unstacking: {batch_lengths}"
            )

        stat: Stat = {  # TODO: update stat calculations to maintain any multi-index batch index.
            k: v.unstack_batch_multi_index(errors="ignore", unstacked_dim_order=None)
            if isinstance(v, Tensor)
            else float(v)
            for k, v in self.stat.items()
        }
        return self.__class__(
            members=members,
            stat=stat,
            id=self.id,
            applied_ops=self.applied_ops,
        )

    def copy(self, deep: bool = False) -> Self:
        """Return a copy of the sample.

        Args:
            deep: Whether to perform a deep copy of the members and stat.
        """
        if deep:
            cp = copy.deepcopy
        else:
            cp = copy.copy

        return self.__class__(
            members=cp(self.members),
            stat=cp(self.stat),
            id=self.id,
            applied_ops=self.applied_ops,
        )
