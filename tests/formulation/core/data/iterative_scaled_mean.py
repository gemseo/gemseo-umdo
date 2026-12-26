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
"""The iterative sampling estimator of a statistic of the user.

The note "Add a statistic" of the explanations includes the section of this module.
"""

# --8<-- [start:estimator]
from __future__ import annotations

from typing import TYPE_CHECKING

from numpy import array
from openturns import IterativeMoments
from scaled_mean import ScaledMean_Settings

from gemseo_umdo.formulation.estimator.iterative_sampling.base import (
    BaseIterativeSamplingEstimator,
)

if TYPE_CHECKING:
    from gemseo.util.typing import RealArray


class ScaledMean(BaseIterativeSamplingEstimator[ScaledMean_Settings]):
    """Iterative estimator of a shifted and scaled mean."""

    def _create_estimator(self, size: int) -> None:
        self._estimator = IterativeMoments(1, size)

    def _create_jac_estimator(self, size: int) -> None:
        self._jac_estimator = IterativeMoments(1, size)

    def _get_estimation(self) -> RealArray:
        settings = self._settings
        mean = array(self._estimator.getMean())
        return settings.scale * mean + sum(settings.offsets)

    def _get_estimation_jacobian(self) -> RealArray:
        return self._settings.scale * array(self._jac_estimator.getMean())


# --8<-- [end:estimator]
