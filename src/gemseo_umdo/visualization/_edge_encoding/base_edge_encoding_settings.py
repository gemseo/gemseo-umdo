# Copyright 2021 IRT Saint Exupéry, https://www.irt-saintexupery.com
#
# This program is free software; you can redistribute it and/or
# modify it under the terms of the GNU Lesser General Public
# License version 3 as published by the Free Software Foundation.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program; if not, write to the Free Software Foundation,
# Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301, USA.
"""The base settings of an encoding of the dispersions by the edges."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

from gemseo.util.pydantic import BasePydanticModel

if TYPE_CHECKING:
    from collections.abc import Callable


def compute_level(
    value: float,
    lower: float,
    upper: float,
    transform: Callable[[float], float] = float,
) -> float:
    """Return the level of a positive measure.

    Args:
        value: The positive measure.
        lower: The measure whose level is 0.
        upper: The measure whose level is 1.
        transform: The transformation of the measures
            before their linear mapping to levels.

    Returns:
        The level of the measure in $[0, 1]$,
        1 when `lower` and `upper` are equal.
    """
    offset = transform(lower)
    scale = transform(upper) - offset
    if scale == 0.0:
        return 1.0

    return (transform(value) - offset) / scale


class BaseEdgeEncodingSettings(BasePydanticModel, frozen=True):
    """The settings of an encoding of the dispersions by the edges.

    They are frozen,
    so that an instance can be shared, e.g. as a default value.
    """

    @property
    @abstractmethod
    def _degenerate_thickness(self) -> float:
        """The thickness of the edges of the degenerate components.

        It is at most the thickness of any edge encoding a dispersion.
        """

    @abstractmethod
    def _get_edge_attributes(
        self, value: float, smallest_value: float, largest_value: float
    ) -> dict[str, str]:
        """Return the attributes of an edge encoding a positive dispersion.

        Args:
            value: The positive finite dispersion,
                at most `largest_value`.
            smallest_value: The smallest positive finite dispersion of the graph.
            largest_value: The largest positive finite dispersion of the graph.

        Returns:
            The attributes of the edge.
        """
