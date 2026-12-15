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
"""Base estimator of statistic associated with a U-MDO formulation."""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import Generic
from typing import NoReturn
from typing import TypeVar

from gemseo.util.metaclass import ABCGoogleDocstringInheritanceMeta

if TYPE_CHECKING:
    from gemseo.util.typing import RealArray

    from gemseo_umdo.statistic.settings.core.base import BaseStatisticSettings


StatisticSettingsT = TypeVar("StatisticSettingsT", bound="BaseStatisticSettings")
"""The type of the settings of a statistic."""


class BaseStatisticEstimator(
    Generic[StatisticSettingsT], metaclass=ABCGoogleDocstringInheritanceMeta
):
    """The base statistic estimator for U-MDO formulations.

    An estimator of a statistic `X` derives
    from the base estimator of a statistic estimation technique,
    parametrized by the settings of the statistic,
    e.g. `class X(BaseSamplingEstimator[X_Settings])`,
    and reads them from `_settings`.
    It implements
    [estimate_statistic()][gemseo_umdo.formulation.estimator.base.BaseStatisticEstimator.estimate_statistic]
    and, when
    [can_compute_jacobian][gemseo_umdo.formulation.estimator.base.BaseStatisticEstimator.can_compute_jacobian]
    is `True`,
    [compute_jacobian()][gemseo_umdo.formulation.estimator.base.BaseStatisticEstimator.compute_jacobian],
    whose arguments depend on the technique.
    """

    can_compute_jacobian: ClassVar[bool] = False
    """Whether the estimator can estimate the Jacobian of the statistic.

    This Jacobian is taken with respect to the design variables
    and only the sampling and PCE techniques use it.
    When it cannot be estimated,
    requesting it raises a `NotImplementedError`;
    the Jacobian can then be approximated by finite differences,
    with
    [set_differentiation_method()][gemseo.scenario.evaluation.EvaluationScenario.set_differentiation_method]
    of the scenario.
    """

    _settings: StatisticSettingsT
    """The settings of the statistic."""

    def __init__(self, settings: StatisticSettingsT) -> None:
        """
        Args:
            settings: The settings of the statistic.
        """  # noqa: D205 D212 D415
        self._settings = settings

    @property
    def min_n_samples(self) -> int:
        """The minimum number of samples to estimate the statistic and its Jacobian.

        This number is used by
        [Sampling][gemseo_umdo.formulation.sampling.Sampling],
        which raises a `ValueError` when fewer samples are available.
        A subclass overrides it when the statistic requires more than one sample,
        e.g. 2 for a variance.
        """
        return 1

    @abstractmethod
    def estimate_statistic(self, *args: Any, **kwargs: Any) -> RealArray:  # noqa: D102
        """Estimate the statistic.

        Args:
            *args: The mandatory arguments.
            **kwargs: The optional arguments.

        Returns:
            The estimation of the statistic.
        """

    def compute_jacobian(self, *args: Any, **kwargs: Any) -> RealArray:  # noqa: D102
        """Compute the Jacobian of the statistic estimation.

        Args:
            *args: The mandatory arguments.
            **kwargs: The optional arguments.

        Returns:
            The Jacobian of the statistic estimation.
        """
        self._raise_not_implemented("compute_jacobian", is_jacobian=True)

    def _raise_not_implemented(self, name: str, is_jacobian: bool = False) -> NoReturn:
        """Raise an error for a method that the subclass does not implement.

        Args:
            name: The name of the method.
            is_jacobian: Whether the method is used to estimate the Jacobian,
                in which case the subclass can set
                [can_compute_jacobian][gemseo_umdo.formulation.estimator.base.BaseStatisticEstimator.can_compute_jacobian]
                to `False` instead.

        Raises:
            NotImplementedError: Always.
        """
        msg = f"The class {self.__class__.__name__} must implement {name}"
        if is_jacobian:
            msg += " or set can_compute_jacobian to False"
        msg += "."
        raise NotImplementedError(msg)
