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
"""Base statistic estimator for U-MDO formulation based on control variates."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING
from typing import ClassVar

from gemseo.util.constant import epsilon

from gemseo_umdo.formulation.estimator.base import BaseStatisticEstimator
from gemseo_umdo.formulation.estimator.base import StatisticSettingsT

if TYPE_CHECKING:
    from gemseo.util.typing import RealArray


class BaseControlVariateEstimator(BaseStatisticEstimator[StatisticSettingsT]):
    """Base statistic estimator for a U-MDO formulation using control variates.

    The statistic is estimated from samples of the output
    and from a surrogate model used as control variate,
    namely a first-order Taylor polynomial or a regressor.
    """

    uses_large_sample_predictions: ClassVar[bool] = False
    """Whether the estimation uses the predictions at the large sample."""

    uses_surrogate_variance: ClassVar[bool] = False
    """Whether the estimation uses the variance of the surrogate model."""

    @abstractmethod
    def estimate_statistic(
        self,
        evaluations: RealArray,
        surrogate_mean: RealArray,
        surrogate_variance: RealArray | None,
        predictions: RealArray,
        large_sample_predictions: RealArray | None,
    ) -> RealArray:
        """
        Args:
            evaluations: The samples of the output,
                shaped as `(n_samples, output_size)`.
            surrogate_mean: The mean of the output of the surrogate model,
                shaped as `(output_size,)`.
            surrogate_variance: The variance of the output of the surrogate model,
                shaped as `(output_size,)`,
                if `uses_surrogate_variance` is `True`.
            predictions: The predictions of the surrogate model
                at the samples of `evaluations`,
                shaped as `(n_samples, output_size)`.
            large_sample_predictions: The predictions of the surrogate model
                at the large sample of the uncertain variables,
                shaped as `(n_large_samples, output_size)`,
                if `uses_large_sample_predictions` is `True`.
        """  # noqa: D205 D212 D415

    @staticmethod
    def _compute_opposite_scaled_covariance(
        data: RealArray, cv_data: RealArray
    ) -> RealArray:
        """Compute the opposite scaled covariance between data and control variate data.

        Args:
            data: The high-fidelity data.
            cv_data: The control variate data.

        Returns:
            The opposite of the scaled covariance between data and control variate data.
        """
        centered_cv_data = cv_data - cv_data.mean(axis=0)
        den = (centered_cv_data**2).sum(axis=0)
        den[den < epsilon] = epsilon
        return -((data - data.mean(axis=0)) * centered_cv_data).sum(axis=0) / den
