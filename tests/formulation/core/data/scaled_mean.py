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
"""A statistic of the user and its sampling estimator.

The note "Add a statistic" of the explanations includes the sections of this module.
"""

# ruff: noqa: N801
# --8<-- [start:settings]
from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import Field

from gemseo_umdo.formulation.estimator.sampling.base import BaseSamplingEstimator
from gemseo_umdo.statistic.settings.core.base import BaseStatisticSettings

if TYPE_CHECKING:
    from typing import Self

    from gemseo.util.typing import RealArray


class ScaledMean_Settings(BaseStatisticSettings):
    """The settings of a shifted and scaled mean."""

    scale: float = Field(1.0, description="The factor multiplying the mean.")

    offsets: list[float] = Field(
        default_factory=list,
        description="The offsets whose sum is added to the scaled mean.",
    )
    # --8<-- [end:settings]

    def make_conservative(self, from_below: bool) -> Self:
        # A shallow copy sharing the mutable fields with these settings,
        # to check that the U-MDO formulations leave the settings of the user unchanged.
        return self.model_copy(update={"scale": self.scale})


# --8<-- [start:estimator]
class ScaledMean(BaseSamplingEstimator[ScaledMean_Settings]):
    """Estimator of a shifted and scaled mean."""

    def estimate_statistic(self, samples: RealArray) -> RealArray:
        return self._settings.scale * samples.mean(0) + sum(self._settings.offsets)

    def compute_jacobian(self, samples: RealArray, jac_samples: RealArray) -> RealArray:
        return self._settings.scale * jac_samples.mean(0)


# --8<-- [end:estimator]
