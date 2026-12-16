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
"""Base statistic estimator for U-MDO formulations based on PCE."""

from __future__ import annotations

from abc import abstractmethod
from enum import Enum
from enum import auto
from typing import TYPE_CHECKING
from typing import ClassVar

from gemseo_umdo.formulation.estimator.base import BaseStatisticEstimator
from gemseo_umdo.formulation.estimator.base import StatisticSettingsT

if TYPE_CHECKING:
    from gemseo.util.typing import RealArray


class PCEStatistic(Enum):
    """A statistic of the PCE."""

    MEAN = auto()
    """The mean."""

    STANDARD_DEVIATION = auto()
    """The standard deviation."""

    VARIANCE = auto()
    """The variance."""


class BasePCEEstimator(BaseStatisticEstimator[StatisticSettingsT]):
    """Base statistic estimator for a U-MDO formulation using PCE.

    The statistic is a function of statistics of the PCE,
    namely its mean, standard deviation and variance,
    estimated at the current design point.

    A subclass must list in
    [pce_statistics][gemseo_umdo.formulation.estimator.pce.base.BasePCEEstimator.pce_statistics]
    the statistics of the PCE it uses,
    among the members of
    [PCEStatistic][gemseo_umdo.formulation.estimator.pce.base.PCEStatistic],
    and implement
    [estimate_statistic()][gemseo_umdo.formulation.estimator.pce.base.BasePCEEstimator.estimate_statistic]
    and
    [compute_jacobian()][gemseo_umdo.formulation.estimator.pce.base.BasePCEEstimator.compute_jacobian]
    with one positional argument per statistic, in the same order.
    For example,
    a margin uses `(PCEStatistic.MEAN, PCEStatistic.STANDARD_DEVIATION)`
    and implements `estimate_statistic(mean, standard_deviation)`
    and `compute_jacobian(mean_jac, standard_deviation_jac)`.

    This base class sets
    [can_compute_jacobian][gemseo_umdo.formulation.estimator.pce.base.BasePCEEstimator.can_compute_jacobian]
    to `True`:
    a subclass that does not implement
    [compute_jacobian()][gemseo_umdo.formulation.estimator.pce.base.BasePCEEstimator.compute_jacobian]
    must set `can_compute_jacobian = False`,
    as the default implementation raises a `NotImplementedError`.
    """

    can_compute_jacobian: ClassVar[bool] = True

    pce_statistics: ClassVar[tuple[PCEStatistic, ...]]
    """The statistics of the PCE used by the estimator.

    A subclass must set this attribute, which has no default value.
    """

    @abstractmethod
    def estimate_statistic(self, *args: RealArray) -> RealArray:
        """
        Args:
            *args: The statistics of the PCE listed in
                [pce_statistics][gemseo_umdo.formulation.estimator.pce.base.BasePCEEstimator.pce_statistics],
                in this order,
                each one being an array of shape `(output_size,)`.
        """  # noqa: D205 D212 D415

    def compute_jacobian(self, *args: RealArray) -> RealArray:
        """
        Args:
            *args: The Jacobians of the statistics of the PCE
                listed in
                [pce_statistics][gemseo_umdo.formulation.estimator.pce.base.BasePCEEstimator.pce_statistics],
                in this order,
                with respect to the design variables,
                each one being an array of shape `(output_size, n_design_variables)`.
        """  # noqa: D205 D212 D415
        return super().compute_jacobian(*args)
