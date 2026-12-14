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
"""Base statistic estimator for sampling-based U-MDO formulations."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING
from typing import ClassVar

from gemseo_umdo.formulation.estimator.base import BaseStatisticEstimator
from gemseo_umdo.formulation.estimator.base import StatisticSettingsT

if TYPE_CHECKING:
    from gemseo.util.typing import RealArray


class BaseSamplingEstimator(BaseStatisticEstimator[StatisticSettingsT]):
    """Base statistic estimator for a U-MDO formulation using sampling.

    The statistic is estimated at once from all the samples of the output,
    when `estimate_statistics_iteratively` is `False`
    in the settings
    [Sampling_Settings][gemseo_umdo.formulation.sampling_settings.Sampling_Settings]
    of
    [Sampling][gemseo_umdo.formulation.sampling.Sampling].
    The estimators of
    [Surrogate][gemseo_umdo.formulation.surrogate.Surrogate]
    are also the ones of this technique,
    the samples being predictions of the surrogate model.

    A subclass implements
    [estimate_statistic()][gemseo_umdo.formulation.estimator.sampling.base.BaseSamplingEstimator.estimate_statistic]
    and
    [compute_jacobian()][gemseo_umdo.formulation.estimator.sampling.base.BaseSamplingEstimator.compute_jacobian].
    This base class sets
    [can_compute_jacobian][gemseo_umdo.formulation.estimator.sampling.base.BaseSamplingEstimator.can_compute_jacobian]
    to `True`:
    a subclass that does not implement
    [compute_jacobian()][gemseo_umdo.formulation.estimator.sampling.base.BaseSamplingEstimator.compute_jacobian]
    must set `can_compute_jacobian = False`.

    A subclass can override
    [min_n_samples][gemseo_umdo.formulation.estimator.base.BaseStatisticEstimator.min_n_samples],
    e.g. 2 for a variance.
    """

    can_compute_jacobian: ClassVar[bool] = True

    @abstractmethod
    def estimate_statistic(self, samples: RealArray) -> RealArray:
        """
        Args:
            samples: The samples of the output,
                shaped as `(n_samples, output_size)`.
        """  # noqa: D205 D212

    def compute_jacobian(self, samples: RealArray, jac_samples: RealArray) -> RealArray:
        """
        Args:
            samples: The samples of the output,
                shaped as `(n_samples, output_size)`.
            jac_samples: The samples of the Jacobian of the output
                with respect to the design variables,
                shaped as `(n_samples, output_size, n_design_variables)`.

        Raises:
            NotImplementedError: When the subclass does not implement this method.
        """  # noqa: D205 D212
        msg = (
            f"The class {self.__class__.__name__} must implement compute_jacobian "
            "or set can_compute_jacobian to False."
        )
        raise NotImplementedError(msg)
