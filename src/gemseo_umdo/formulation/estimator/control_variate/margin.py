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
"""Estimator of a margin for U-MDO formulations based on control variates."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import ClassVar

from gemseo_umdo.formulation.estimator.control_variate.base import (
    BaseControlVariateEstimator,
)
from gemseo_umdo.formulation.estimator.control_variate.mean import Mean
from gemseo_umdo.formulation.estimator.control_variate.standard_deviation import (
    StandardDeviation,
)
from gemseo_umdo.statistic.settings.margin import Margin_Settings
from gemseo_umdo.statistic.settings.mean import Mean_Settings
from gemseo_umdo.statistic.settings.standard_deviation import StandardDeviation_Settings

if TYPE_CHECKING:
    from gemseo.util.typing import RealArray


class Margin(BaseControlVariateEstimator[Margin_Settings]):
    """Estimator of a margin, i.e. mean + factor * deviation."""

    # A margin uses what its estimators of the mean and standard deviation use.
    uses_large_sample_predictions: ClassVar[bool] = (
        Mean.uses_large_sample_predictions
        or StandardDeviation.uses_large_sample_predictions
    )

    uses_surrogate_variance: ClassVar[bool] = (
        Mean.uses_surrogate_variance or StandardDeviation.uses_surrogate_variance
    )

    __mean: Mean
    """The iterative estimator of the mean."""

    __standard_deviation: StandardDeviation
    """The iterative estimator of the standard deviation."""

    def __init__(self, settings: Margin_Settings) -> None:
        """
        Args:
            settings: The settings of the margin.
        """  # noqa: D205 D212 D415
        super().__init__(settings)
        self.__mean = Mean(Mean_Settings())
        self.__standard_deviation = StandardDeviation(StandardDeviation_Settings())

    @property
    def min_n_samples(self) -> int:  # noqa: D102
        return self.__standard_deviation.min_n_samples

    def estimate_statistic(  # noqa: D102
        self,
        evaluations: RealArray,
        surrogate_mean: RealArray,
        surrogate_variance: RealArray | None,
        predictions: RealArray,
        large_sample_predictions: RealArray | None,
    ) -> RealArray:
        m = self.__mean.estimate_statistic(
            evaluations,
            surrogate_mean,
            surrogate_variance,
            predictions,
            large_sample_predictions,
        )
        s = self.__standard_deviation.estimate_statistic(
            evaluations,
            surrogate_mean,
            surrogate_variance,
            predictions,
            large_sample_predictions,
        )
        return m + self._settings.factor * s
