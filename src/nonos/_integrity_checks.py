__all__ = [
    "MaybeExceptions",
    "check_field_operands",
    "collect_dtype_exceptions",
    "collect_shape_exceptions",
    "compile_exceptions",
]
from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass
from typing import TYPE_CHECKING, Any, final

import numpy as np

if TYPE_CHECKING:
    from nonos.api.analysis import Field


@final
@dataclass(frozen=True, slots=True)
class MaybeExceptions:
    """A candidate exception group, allowed to be empty"""

    message: str
    _: KW_ONLY
    exceptions: Sequence[Exception]

    @classmethod
    def from_candidates(
        cls, message: str, /, *candidates: "MaybeExceptions"
    ) -> "MaybeExceptions":
        return cls(
            message=message,
            exceptions=[exc for c in candidates if (exc := c.compile()) is not None],
        )

    def compile(self) -> Exception | None:
        match len(self.exceptions):
            case 0:
                return None
            case 1:
                return self.exceptions[0]
            case _:
                return ExceptionGroup(self.message, self.exceptions)


def compile_exceptions(
    top_msg: str,
    /,
    *candidate_groups: MaybeExceptions,
) -> Exception | None:
    return MaybeExceptions.from_candidates(
        top_msg,
        *candidate_groups,
    ).compile()


def collect_shape_exceptions(
    arr_shape: tuple[int, int, int],
    coordinates_shape: tuple[int, int, int],
    /,
) -> MaybeExceptions:
    exceptions: list[Exception] = []

    msg_template = (
        "shape mismatch along axis {axis}: array has {array_size} elements, "
        "while cell edges have {coord_size}. "
        "Expected cell edges to be exactly 1 element longer than array in each dimension."
    )
    for i, (s1, s2) in enumerate(zip(arr_shape, coordinates_shape, strict=True)):
        if s1 + 1 == s2:
            continue
        exceptions.append(
            TypeError(msg_template.format(axis=i, array_size=s1, coord_size=s2))
        )
    return MaybeExceptions(
        "multiple issues with input shapes",
        exceptions=exceptions,
    )


def collect_dtype_exceptions(*dtypes: np.dtype[Any]) -> MaybeExceptions:
    exceptions: list[Exception] = []
    if len(unique_kinds := {dt.kind for dt in dtypes}) > 1:
        exceptions.append(TypeError(f"mixed dtype kinds: {sorted(unique_kinds)}"))
    if len(unique_sizes := {dt.itemsize for dt in dtypes}) > 1:
        exceptions.append(TypeError(f"mixed dtype itemsizes: {sorted(unique_sizes)}"))
    return MaybeExceptions(
        message="multiple issues with input dtypes",
        exceptions=exceptions,
    )


def check_field_operands(f1: "Field[Any]", f2: "Field[Any]") -> Exception | None:
    exceptions: list[Exception] = []
    if f1.shape != f2.shape:
        exceptions.append(TypeError("operands have incompatible shapes"))
    elif f1.coordinates != f2.coordinates:
        exceptions.append(TypeError("operands have incompatible coordinates"))
    if f1.dtype.kind != f2.dtype.kind or f1.dtype.itemsize != f2.dtype.itemsize:
        exceptions.append(TypeError("operands have incompatible dtypes"))
    return MaybeExceptions(
        "multiple issues with operands",
        exceptions=exceptions,
    ).compile()
