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
"""The settings of the encoding of the dispersions by the edge thickness."""

from __future__ import annotations

from pydantic import Field

from gemseo_umdo.visualization._edge_encoding.base_edge_encoding_settings import (
    BaseEdgeEncodingSettings,
)
from gemseo_umdo.visualization._edge_encoding.base_edge_encoding_settings import (
    compute_level,
)


class ThicknessEncodingSettings(BaseEdgeEncodingSettings):
    """The settings of the encoding of the dispersions by the edge thickness.

    The thickness of an edge is proportional to the dispersion,
    the most dispersed coupling being drawn with the maximum thickness.
    """

    maximum_thickness: float = Field(
        5.0,
        gt=0.0,
        description="""The maximum thickness of a line,
given to the edge of the most dispersed coupling.

The edges of the other non-degenerate components
are at least `minimum_thickness` thick.""",
    )

    minimum_thickness: float = Field(
        0.1,
        ge=0.0,
        description="""The minimum thickness of a line,
given to the edges of the non-degenerate components
whose dispersion is small,
so that they remain visible,
and to the edges of the degenerate components.

If it is greater than `maximum_thickness`,
use `maximum_thickness`.""",
    )

    @property
    def _degenerate_thickness(self) -> float:
        return min(self.minimum_thickness, self.maximum_thickness)

    def _get_edge_attributes(  # noqa: D102
        self, value: float, smallest_value: float, largest_value: float
    ) -> dict[str, str]:
        level = compute_level(value, 0.0, largest_value)
        thickness = max(
            round(level * self.maximum_thickness, 2), self._degenerate_thickness
        )
        return {"penwidth": str(thickness)}
