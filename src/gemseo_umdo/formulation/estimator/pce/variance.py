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
"""Estimator of the variance for a U-MDO formulations based on PCE."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gemseo_umdo.formulation.estimator.pce.base import BasePCEEstimator
from gemseo_umdo.formulation.estimator.pce.base import PCEStatistic
from gemseo_umdo.statistic.settings.variance import Variance_Settings

if TYPE_CHECKING:
    from typing import ClassVar

    from gemseo.util.typing import RealArray


class Variance(BasePCEEstimator[Variance_Settings]):
    """Estimator of the variance."""

    pce_statistics: ClassVar[tuple[PCEStatistic]] = (PCEStatistic.VARIANCE,)

    def estimate_statistic(self, variance: RealArray) -> RealArray:
        """Estimate the variance.

        Args:
            variance: The variance of the PCE,
                shaped as `(output_size,)`.

        Returns:
            The estimation of the variance.
        """
        return variance

    def compute_jacobian(self, variance_jac: RealArray) -> RealArray:
        """Compute the Jacobian of the estimation of the variance.

        Args:
            variance_jac: The Jacobian of the variance of the PCE
                with respect to the design variables,
                shaped as `(output_size, n_design_variables)`.

        Returns:
            The Jacobian of the estimation of the variance.
        """
        return variance_jac
