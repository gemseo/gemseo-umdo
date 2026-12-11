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
"""Base statistic estimator for U-MDO formulations based on Taylor polynomials."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING

from gemseo_umdo.formulation.estimator.base import BaseStatisticEstimator
from gemseo_umdo.formulation.estimator.base import StatisticSettingsT

if TYPE_CHECKING:
    from gemseo.space import RandomSpace
    from gemseo.util.typing import RealArray


class BaseTaylorPolynomialEstimator(BaseStatisticEstimator[StatisticSettingsT]):
    """Base statistic estimator for a U-MDO formulation using Taylor polynomials.

    The statistic is estimated from the Taylor polynomial of the output
    at the mean of the uncertain variables.

    Contrary to the estimators of the other techniques,
    the constructor takes the uncertain space before the settings;
    the standard deviations of the uncertain variables
    are stored in `_standard_deviations`.

    A subclass implements `estimate_statistic(func, jac, hess)`.
    """

    _standard_deviations: RealArray
    """The standard deviations associated with each component of the uncertain space."""

    def __init__(
        self,
        uncertain_space: RandomSpace,
        settings: StatisticSettingsT,
    ) -> None:
        """
        Args:
            uncertain_space: The uncertain variables
                with their probability distributions.
        """  # noqa: D205 D212 D415
        super().__init__(settings)
        self._standard_deviations = (
            uncertain_space.variables.distribution.standard_deviation
        )

    @abstractmethod
    def estimate_statistic(
        self, func: RealArray, jac: RealArray, hess: RealArray | None
    ) -> RealArray:
        """
        Args:
            func: The value of the output
                at the mean of the uncertain variables,
                shaped as `(output_size,)`.
            jac: The Jacobian of the output
                with respect to the uncertain variables
                at the mean of the uncertain variables,
                shaped as `(output_size, n_uncertain_variables)`.
            hess: The Hessian of the output
                with respect to the uncertain variables
                at the mean of the uncertain variables,
                shaped as
                `(output_size, n_uncertain_variables, n_uncertain_variables)`,
                if the Taylor polynomial is of second order;
                otherwise `None`.
        """  # noqa: D205 D212 D415 E112
