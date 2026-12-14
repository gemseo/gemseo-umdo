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
"""Base statistic iterative estimator for sampling-based U-MDO formulations."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import ClassVar

from gemseo_umdo.formulation.estimator.base import BaseStatisticEstimator
from gemseo_umdo.formulation.estimator.base import StatisticSettingsT

if TYPE_CHECKING:
    from gemseo.util.typing import RealArray
    from openturns import IterativeAlgorithmImplementation


class BaseIterativeSamplingEstimator(BaseStatisticEstimator[StatisticSettingsT]):
    """Base statistic iterative estimator for a U-MDO formulation using sampling.

    The statistic is updated after each sample of the output,
    when `estimate_statistics_iteratively` is `True`
    in the settings
    [Sampling_Settings][gemseo_umdo.formulation.sampling_settings.Sampling_Settings]
    of
    [Sampling][gemseo_umdo.formulation.sampling.Sampling],
    which is the default.
    The samples are not stored.

    The estimation is delegated to an iterative algorithm of OpenTURNS,
    e.g. `openturns.IterativeMoments`.
    A subclass implements the following hooks:

    - `_create_estimator(size)` sets `_estimator`
      to an iterative algorithm for an output of dimension `size`,
    - `_get_estimation()` returns the current estimation from `_estimator`,

    and, when
    [can_compute_jacobian][gemseo_umdo.formulation.estimator.iterative_sampling.base.BaseIterativeSamplingEstimator.can_compute_jacobian]
    is `True`:

    - `_create_jac_estimator(size)` sets `_jac_estimator`
      to an iterative algorithm for a flattened Jacobian of size `size`,
    - `_get_estimation_jacobian()` returns the current estimation
      of the Jacobian of the statistic from `_jac_estimator`.

    This base class sets
    [can_compute_jacobian][gemseo_umdo.formulation.estimator.iterative_sampling.base.BaseIterativeSamplingEstimator.can_compute_jacobian]
    to `True`:
    a subclass that does not implement the Jacobian hooks
    must set `can_compute_jacobian = False`.

    Alternatively,
    a subclass can override
    [estimate_statistic()][gemseo_umdo.formulation.estimator.iterative_sampling.base.BaseIterativeSamplingEstimator.estimate_statistic],
    [compute_jacobian()][gemseo_umdo.formulation.estimator.iterative_sampling.base.BaseIterativeSamplingEstimator.compute_jacobian]
    and
    [reset()][gemseo_umdo.formulation.estimator.iterative_sampling.base.BaseIterativeSamplingEstimator.reset],
    e.g. to combine other iterative estimators.
    """

    can_compute_jacobian: ClassVar[bool] = True

    _estimator: IterativeAlgorithmImplementation | None
    """The iterative estimator of the statistic.

    `None` before the first call to
    [estimate_statistic()][gemseo_umdo.formulation.estimator.iterative_sampling.base.BaseIterativeSamplingEstimator.estimate_statistic]
    since the last reset.
    """

    _jac_estimator: IterativeAlgorithmImplementation | None
    """The iterative estimator of the Jacobian of the statistic.

    `None` before the first call to
    [compute_jacobian()][gemseo_umdo.formulation.estimator.iterative_sampling.base.BaseIterativeSamplingEstimator.compute_jacobian]
    since the last reset.
    """

    shape: tuple[int] | None
    """The shape of the output of interest, if known."""

    jac_shape: tuple[int, int] | None
    """The shape of the Jacobian, if known."""

    def __init__(self, settings: StatisticSettingsT) -> None:  # noqa: D107
        super().__init__(settings)
        self.shape = None
        self.jac_shape = None
        self._estimator = None
        self._jac_estimator = None

    def reset(self) -> None:
        """Reset the estimator of the statistic."""
        # The estimators are created at the first estimation after the reset.
        self._estimator = None
        self._jac_estimator = None

    def _create_estimator(self, size: int) -> None:
        """Create the iterative estimator of the output of the statistic.

        Args:
            size: The dimension of the output.

        Raises:
            NotImplementedError: When the subclass does not implement this hook.
        """
        msg = f"The class {self.__class__.__name__} must implement _create_estimator."
        raise NotImplementedError(msg)

    def _create_jac_estimator(self, size: int) -> None:
        """Create the iterative estimator of the Jacobian of the statistic.

        Args:
            size: The size of the Jacobian matrix.

        Raises:
            NotImplementedError: When the subclass does not implement this hook.
        """
        msg = (
            f"The class {self.__class__.__name__} must implement "
            "_create_jac_estimator or set can_compute_jacobian to False."
        )
        raise NotImplementedError(msg)

    def _get_estimation(self) -> RealArray:
        """Return the current estimation of the statistic.

        Returns:
            The current estimation of the statistic.

        Raises:
            NotImplementedError: When the subclass does not implement this hook.
        """
        msg = f"The class {self.__class__.__name__} must implement _get_estimation."
        raise NotImplementedError(msg)

    def _get_estimation_jacobian(self) -> RealArray:
        """Return the Jacobian of the current estimation of the statistic.

        Returns:
            The Jacobian of the current estimation of the statistic.

        Raises:
            NotImplementedError: When the subclass does not implement this hook.
        """
        msg = (
            f"The class {self.__class__.__name__} must implement "
            "_get_estimation_jacobian or set can_compute_jacobian to False."
        )
        raise NotImplementedError(msg)

    def estimate_statistic(self, value: RealArray) -> RealArray:
        """
        Args:
            value: The value of the output at a new sample,
                shaped as `(output_size,)`.
        """  # noqa: D205 D212
        if self._estimator is None:
            self.shape = value.shape
            self._create_estimator(value.size)

        self._estimator.increment(value.ravel())
        return self._get_estimation().reshape(self.shape)

    def compute_jacobian(self, value: RealArray, jac_value: RealArray) -> RealArray:
        """
        Args:
            value: The value of the output at a new sample,
                shaped as `(output_size,)`.
                [estimate_statistic()][gemseo_umdo.formulation.estimator.iterative_sampling.base.BaseIterativeSamplingEstimator.estimate_statistic]
                must be called with `value` just before,
                as the estimation of the Jacobian may use
                the estimation of the statistic
                from the samples up to `value` included.
            jac_value: The value of the Jacobian of the output
                with respect to the design variables at this sample,
                shaped as `(output_size, n_design_variables)`.
        """  # noqa: D205 D212
        if self._jac_estimator is None:
            self.jac_shape = jac_value.shape
            self._create_jac_estimator(jac_value.size)

        self._jac_estimator.increment(jac_value.ravel())
        return self._get_estimation_jacobian().reshape(self.jac_shape)
