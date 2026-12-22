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
"""Estimators of the variance for U-MDO formulation based on control variates."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import ClassVar

from gemseo_umdo.formulation.estimator.base import StatisticSettingsT
from gemseo_umdo.formulation.estimator.control_variate.base import (
    BaseControlVariateEstimator,
)

if TYPE_CHECKING:
    from gemseo.util.typing import RealArray


class Variance(BaseControlVariateEstimator[StatisticSettingsT]):
    """Estimator of the variance."""

    uses_surrogate_variance: ClassVar[bool] = True

    @property
    def min_n_samples(self) -> int:  # noqa: D102
        return 2

    def estimate_statistic(  # noqa: D102
        self,
        evaluations: RealArray,
        surrogate_mean: RealArray,
        surrogate_variance: RealArray | None,
        predictions: RealArray,
        large_sample_predictions: RealArray | None,
    ) -> RealArray:
        diff2 = (evaluations - evaluations.mean(0)) ** 2
        cv_diff2 = (predictions - predictions.mean(0)) ** 2
        alpha = self._compute_opposite_scaled_covariance(diff2, cv_diff2)
        return (diff2.mean(0) + alpha * (cv_diff2.mean(0) - surrogate_variance)).ravel()
