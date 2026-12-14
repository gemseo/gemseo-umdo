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
from typing import TYPE_CHECKING
from typing import ClassVar

from gemseo_umdo.formulation.estimator.base import BaseStatisticEstimator
from gemseo_umdo.formulation.estimator.base import StatisticSettingsT

if TYPE_CHECKING:
    from gemseo.util.typing import RealArray


class BasePCEEstimator(BaseStatisticEstimator[StatisticSettingsT]):
    """Base statistic estimator for a U-MDO formulation using PCE.

    The statistic is a function of statistics of the PCE,
    namely its mean, standard deviation and variance,
    estimated at the current design point.

    A subclass lists in
    [arg_names][gemseo_umdo.formulation.estimator.pce.base.BasePCEEstimator.arg_names]
    the names of the statistics of the PCE it uses,
    among
    [mean_arg_name][gemseo_umdo.formulation.estimator.pce.base.BasePCEEstimator.mean_arg_name],
    [std_arg_name][gemseo_umdo.formulation.estimator.pce.base.BasePCEEstimator.std_arg_name]
    and
    [var_arg_name][gemseo_umdo.formulation.estimator.pce.base.BasePCEEstimator.var_arg_name],
    and implements
    [estimate_statistic()][gemseo_umdo.formulation.estimator.pce.base.BasePCEEstimator.estimate_statistic]
    and
    [compute_jacobian()][gemseo_umdo.formulation.estimator.pce.base.BasePCEEstimator.compute_jacobian]
    with one positional argument per name, in the same order.
    For example,
    a margin uses `(mean_arg_name, std_arg_name)`
    and implements `estimate_statistic(mean, standard_deviation)`
    and `compute_jacobian(mean_jac, standard_deviation_jac)`.

    This base class sets
    [can_compute_jacobian][gemseo_umdo.formulation.estimator.pce.base.BasePCEEstimator.can_compute_jacobian]
    to `True`:
    a subclass that does not implement
    [compute_jacobian()][gemseo_umdo.formulation.estimator.pce.base.BasePCEEstimator.compute_jacobian]
    must set `can_compute_jacobian = False`.
    """

    can_compute_jacobian: ClassVar[bool] = True

    mean_arg_name: ClassVar[str] = "mean"
    """The name of the mean of the PCE."""

    std_arg_name: ClassVar[str] = "std"
    """The name of the standard deviation of the PCE."""

    var_arg_name: ClassVar[str] = "var"
    """The name of the variance of the PCE."""

    arg_names: ClassVar[tuple[str, ...]] = ()
    """The names of the statistics of the PCE used by the estimator."""

    @abstractmethod
    def estimate_statistic(self, *args: RealArray) -> RealArray:
        """
        Args:
            *args: The statistics of the PCE named in
                [arg_names][gemseo_umdo.formulation.estimator.pce.base.BasePCEEstimator.arg_names],
                in this order,
                each one being an array of shape `(output_size,)`.
        """  # noqa: D205 D212 D415

    def compute_jacobian(self, *args: RealArray) -> RealArray:
        """
        Args:
            *args: The Jacobians of the statistics of the PCE
                named in
                [arg_names][gemseo_umdo.formulation.estimator.pce.base.BasePCEEstimator.arg_names],
                in this order,
                with respect to the design variables,
                each one being an array of shape `(output_size, n_design_variables)`.

        Raises:
            NotImplementedError: When the subclass does not implement this method.
        """  # noqa: D205 D212 D415
        msg = (
            f"The class {self.__class__.__name__} must implement compute_jacobian "
            "or set can_compute_jacobian to False."
        )
        raise NotImplementedError(msg)
