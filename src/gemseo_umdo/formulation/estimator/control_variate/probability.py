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
"""Estimator of a probability for U-MDO formulations based on control variates."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import ClassVar

from gemseo_umdo.formulation.estimator.control_variate.base import (
    BaseControlVariateEstimator,
)
from gemseo_umdo.statistic.settings.probability import Probability_Settings

if TYPE_CHECKING:
    from gemseo.util.typing import RealArray


class Probability(BaseControlVariateEstimator[Probability_Settings]):
    """Estimator of a probability."""

    uses_large_sample_predictions: ClassVar[bool] = True

    def estimate_statistic(  # noqa: D102
        self,
        evaluations: RealArray,
        surrogate_mean: RealArray,
        surrogate_variance: RealArray | None,
        predictions: RealArray,
        large_sample_predictions: RealArray | None,
    ) -> RealArray:
        settings = self._settings
        compare = settings.comparison_operator
        threshold = settings.threshold
        evaluations = compare(evaluations, threshold)
        predictions = compare(predictions, threshold)
        large_sample_predictions = compare(large_sample_predictions, threshold)
        alpha = self._compute_opposite_scaled_covariance(evaluations, predictions)
        return evaluations.mean(0) + alpha * (
            predictions.mean(0) - large_sample_predictions.mean(0)
        )
