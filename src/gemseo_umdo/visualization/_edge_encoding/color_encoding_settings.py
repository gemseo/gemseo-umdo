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
"""The settings of the encoding of the dispersions by the edge color."""

from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING
from typing import Final

from matplotlib import colormaps
from matplotlib.colors import to_hex
from numpy import log10
from pydantic import Field
from pydantic import field_validator

from gemseo_umdo.visualization._edge_encoding.base_edge_encoding_settings import (
    BaseEdgeEncodingSettings,
)
from gemseo_umdo.visualization._edge_encoding.base_edge_encoding_settings import (
    compute_level,
)

if TYPE_CHECKING:
    from matplotlib.colors import Colormap

_edge_thickness: Final[str] = "3"
"""The thickness of an edge whose color encodes the dispersion."""


class ColorEncodingSettings(BaseEdgeEncodingSettings):
    """The settings of the encoding of the dispersions by the edge color.

    The edges have a constant thickness
    and their color is given by the dispersion on a colormap:
    the most dispersed coupling is drawn
    with the color at the upper bound of `color_map_range`
    and the least dispersed one with the color at its lower bound,
    or at its upper bound when all the dispersions are equal.
    The color reads better than the thickness
    when the dispersions span less than a decade.
    """

    color_map: str = Field(
        "YlOrRd",
        description="""The name of the matplotlib colormap,
used from the least dispersed coupling to the most dispersed one.

The default one goes from yellow to red,
so that the most dispersed couplings are the darkest
and stand out on a white background.""",
    )

    color_map_range: tuple[float, float] = Field(
        (0.35, 1.0),
        description="""The part of the colormap that is used,
as the lower and upper bounds of an interval of $[0, 1]$,
given to the least and most dispersed couplings.

The default lower bound leaves out the lightest colors
of the default colormap,
which would make the least dispersed couplings vanish
on a white background.""",
    )

    log_scale: bool = Field(
        False,
        description="""Whether to place the dispersions on the colormap
with a logarithmic scale.""",
    )

    @field_validator("color_map_range")
    @classmethod
    def _check_color_map_range(
        cls, color_map_range: tuple[float, float]
    ) -> tuple[float, float]:
        """Check that the range of the colormap is an interval of [0, 1].

        Args:
            color_map_range: The range of the colormap.

        Returns:
            The range of the colormap.

        Raises:
            ValueError: When the range of the colormap
                is not an interval of [0, 1].
        """
        lower, upper = color_map_range
        if not 0.0 <= lower <= upper <= 1.0:
            msg = (
                "The range of the colormap must be an interval of [0, 1]; "
                f"got {color_map_range!r}."
            )
            raise ValueError(msg)

        return color_map_range

    @cached_property
    def _colormap(self) -> Colormap:
        """The matplotlib colormap, looked up once as the settings are frozen."""
        return colormaps[self.color_map]

    def _get_edge_attributes(  # noqa: D102
        self, value: float, smallest_value: float, largest_value: float
    ) -> dict[str, str]:
        level = compute_level(
            value,
            smallest_value,
            largest_value,
            log10 if self.log_scale else float,
        )
        lower, upper = self.color_map_range
        color = self._colormap(lower + (upper - lower) * level)
        return {"color": to_hex(color), "penwidth": _edge_thickness}
