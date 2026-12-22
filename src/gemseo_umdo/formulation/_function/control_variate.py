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
"""A function to compute a statistic from `ControlVariate`.

See also [ControlVariate][gemseo_umdo.formulation.control_variate.ControlVariate].
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from typing import Any
from typing import Final
from typing import TypeVar

from gemseo.machine_learning.regression.model.factory import RegressorFactory
from gemseo.util.data_conversion import split_array_to_dict_of_arrays
from numpy import atleast_1d
from numpy import atleast_2d
from numpy import diag
from numpy import diagonal
from numpy.linalg import multi_dot

from gemseo_umdo.formulation._function.base import BaseStatisticFunction
from gemseo_umdo.formulation._function.doe_sample import create_training_dataset
from gemseo_umdo.formulation._function.doe_sample import get_doe_samples
from gemseo_umdo.formulation._function.doe_sample import get_unlearned_output_message

if TYPE_CHECKING:
    from gemseo.core.function.array_function import ArrayFunction
    from gemseo.machine_learning.regression.core.base_regressor_settings import (
        BaseRegressorSettings,
    )
    from gemseo.optimization import OptimizationProblem
    from gemseo.util.typing import RealArray

    from gemseo_umdo.formulation.control_variate import ControlVariate
    from gemseo_umdo.statistic.settings.core.base import BaseStatisticSettings

ControlVariateT = TypeVar("ControlVariateT", bound="ControlVariate")

logger = logging.getLogger(__name__)


_doe_pred_template: Final[str] = "pred_{}"
"""The template for the prediction history name."""

_large_doe_pred_template: Final[str] = "large_pred_{}"
"""The template for the large prediction history name."""

_mean_template: Final[str] = "mean_{}"
"""The template for the name of the mean of a regressor output."""

_variance_template: Final[str] = "variance_{}"
"""The template for the name of the variance of a regressor output."""


def _learns_from_gradients(regressor_settings: BaseRegressorSettings) -> bool:
    """Check whether a regressor learns from the gradients of its outputs.

    Args:
        regressor_settings: The settings of the regressor.

    Returns:
        Whether the regressor learns from the gradients of its outputs,
        e.g. a functional chaos expansion
        using the Jacobian data or the special Jacobian data.
    """
    return getattr(regressor_settings, "learn_jacobian_data", False) or getattr(
        regressor_settings, "use_special_jacobian_data", False
    )


class StatisticFunctionForControlVariate(BaseStatisticFunction[ControlVariateT]):
    """A function to compute a statistic from `ControlVariate`."""

    __mc_problem: OptimizationProblem
    """The evaluation problem defined over the uncertain space for sampling."""

    __input_mean: RealArray
    """The mean of the uncertain input vector."""

    __input_variance: RealArray
    """The variance of the uncertain input vector."""

    __problem: OptimizationProblem
    """The evaluation problem defined over the uncertain space for Taylor."""

    def __init__(
        self,
        umdo_formulation: ControlVariateT,
        output_name: str,
        function_type: ArrayFunction.FunctionType,
        statistic_settings: BaseStatisticSettings,
    ) -> None:
        super().__init__(
            umdo_formulation,
            output_name,
            function_type,
            statistic_settings,
        )
        self.__mc_problem = self._umdo_formulation.mdo_formulation.problem
        formulation = self._umdo_formulation
        distribution = formulation.uncertain_space.variables.distribution
        self.__input_mean = distribution.mean
        self.__input_variance = distribution.standard_deviation**2
        self.__problem = formulation.auxiliary_mdo_formulation.problem

    def _compute_data_for_statistic_estimation(
        self, input_data: RealArray, estimate_jacobian: bool
    ) -> dict[str, Any]:
        umdo_formulation = self._umdo_formulation
        settings = umdo_formulation._settings
        compute_samples = umdo_formulation.compute_samples
        problem = self.__mc_problem
        regressor_settings = settings.regressor_settings
        if regressor_settings is not None:
            doe = compute_samples(problem, use_regressor_doe=True)
            samples = create_training_dataset(
                problem,
                doe,
                with_gradient=_learns_from_gradients(regressor_settings),
            )
            problem.reset()
            regressor = RegressorFactory().create(
                regressor_settings.__class__.__name__.rsplit("_Settings", 1)[0],
                samples,
                settings=regressor_settings,
            )
            regressor.learn()

        doe = compute_samples(problem)
        # The outputs are read at the samples generated by the DOE algorithm,
        # rather than from their histories,
        # so that their samples are aligned with the predictions at these samples.
        data, name_to_mask = get_doe_samples(problem, doe, estimate_jacobian=False)
        # An output missing at all the samples has no entry in the data.
        functions = [f for f in self.__problem.functions if f.name in data]
        uncertain_space = umdo_formulation.uncertain_space
        large_doe = uncertain_space.compute_samples(10000)
        if settings.regressor_settings is None:
            input_variance = self.__input_variance
            mean_input_value = self.__input_mean
            centered_doe = doe - mean_input_value
            for function in functions:
                output_name = function.name
                try:
                    mean = atleast_1d(function.evaluate(mean_input_value))
                    jac = atleast_2d(function.jac(mean_input_value))
                except ValueError:
                    # As the DOE algorithm does at a sample,
                    # a failure of an output stops the estimation
                    # of its own statistics only.
                    logger.exception(
                        "The evaluation of %s or of its Jacobian "
                        "at the mean of the uncertain variables raised a ValueError.",
                        output_name,
                    )
                    continue

                variance = diagonal(multi_dot([jac, diag(input_variance), jac.T]))
                data[_mean_template.format(output_name)] = mean
                data[_variance_template.format(output_name)] = variance
                data[_doe_pred_template.format(output_name)] = (
                    mean + centered_doe[name_to_mask[output_name]] @ jac.T
                )
                data[_large_doe_pred_template.format(output_name)] = (
                    mean + (large_doe - mean_input_value) @ jac.T
                )
        else:
            doe = split_array_to_dict_of_arrays(
                doe,
                {n: v.size for n, v in uncertain_space.variables.items()},
                list(uncertain_space.variables),
            )
            large_doe = split_array_to_dict_of_arrays(
                large_doe,
                {n: v.size for n, v in uncertain_space.variables.items()},
                list(uncertain_space.variables),
            )
            doe_pred = regressor.predict(doe)
            large_doe_pred = regressor.predict(large_doe)
            for function in functions:
                output_name = function.name
                if output_name not in doe_pred:
                    # The regressor does not learn an output
                    # missing at all the samples used to train it.
                    continue

                doe_pred_ = doe_pred[output_name][name_to_mask[output_name]]
                large_doe_pred_ = large_doe_pred[output_name]
                data[_doe_pred_template.format(output_name)] = doe_pred_
                data[_large_doe_pred_template.format(output_name)] = large_doe_pred_
                data[_mean_template.format(output_name)] = doe_pred_.mean(0)
                data[_variance_template.format(output_name)] = large_doe_pred_.var(0)

        return data

    def _compute_statistic_estimation(self, data: dict[str, RealArray]) -> RealArray:
        output_name = self._output_name
        samples = data.get(output_name)
        self._check_n_samples(self._get_n_samples(samples), False)
        mean_name = _mean_template.format(output_name)
        if mean_name not in data:
            regressor_settings = self._umdo_formulation._settings.regressor_settings
            if regressor_settings is None:
                msg = (
                    f"The statistics of {output_name} cannot be estimated, "
                    f"as the evaluation of {output_name} or of its Jacobian failed "
                    "at the mean of the uncertain variables."
                )
            else:
                msg = get_unlearned_output_message(
                    output_name,
                    with_gradient=_learns_from_gradients(regressor_settings),
                )

            raise ValueError(msg)

        return self._statistic_estimator.estimate_statistic(
            samples,
            data[mean_name],
            data[_variance_template.format(output_name)],
            data[_doe_pred_template.format(output_name)],
            data[_large_doe_pred_template.format(output_name)],
        )
