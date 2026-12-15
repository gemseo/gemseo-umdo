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
"""Estimators of a margin for a U-MDO formulation based on PCE."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gemseo_umdo.formulation.estimator.pce.base import BasePCEEstimator
from gemseo_umdo.formulation.estimator.pce.base import PCEStatistic
from gemseo_umdo.statistic.settings.margin import Margin_Settings

if TYPE_CHECKING:
    from typing import ClassVar

    from gemseo.util.typing import RealArray


class Margin(BasePCEEstimator[Margin_Settings]):
    """Estimator of a margin, i.e. mean + factor * deviation."""

    pce_statistics: ClassVar[tuple[PCEStatistic, PCEStatistic]] = (
        PCEStatistic.MEAN,
        PCEStatistic.STANDARD_DEVIATION,
    )

    def estimate_statistic(
        self, mean: RealArray, standard_deviation: RealArray
    ) -> RealArray:
        """Estimate the margin.

        Args:
            mean: The mean of the PCE,
                shaped as `(output_size,)`.
            standard_deviation: The standard deviation of the PCE,
                shaped as `(output_size,)`.

        Returns:
            The estimation of the margin.
        """
        return mean + self._settings.factor * standard_deviation

    def compute_jacobian(
        self, mean_jac: RealArray, standard_deviation_jac: RealArray
    ) -> RealArray:
        """Compute the Jacobian of the estimation of the margin.

        Args:
            mean_jac: The Jacobian of the mean of the PCE
                with respect to the design variables,
                shaped as `(output_size, n_design_variables)`.
            standard_deviation_jac: The Jacobian of the standard deviation of the PCE
                with respect to the design variables,
                shaped as `(output_size, n_design_variables)`.

        Returns:
            The Jacobian of the estimation of the margin.
        """
        return mean_jac + self._settings.factor * standard_deviation_jac
