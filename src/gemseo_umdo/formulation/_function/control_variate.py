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
from numpy import atleast_1d
from numpy import atleast_2d
from numpy import diag
from numpy import diagonal
from numpy.linalg import multi_dot

from gemseo_umdo.formulation._function.base import BaseStatisticFunction
from gemseo_umdo.formulation._function.doe_sample import get_doe_samples

if TYPE_CHECKING:
    from gemseo.core.function.array_function import ArrayFunction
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

    @property
    def uses_large_sample(self) -> bool:
        """Whether the estimation uses the large sample of the uncertain variables.

        The predictions of the control variates at this sample
        give the correction of a probability
        and, with a regressor, the variance of the control variates.
        """
        estimator = self._statistic_estimator
        return estimator.uses_large_sample_predictions or (
            estimator.uses_surrogate_variance
            and self._umdo_formulation._settings.regressor_settings is not None
        )

    def _compute_data_for_statistic_estimation(
        self, input_data: RealArray, estimate_jacobian: bool
    ) -> dict[str, Any]:
        umdo_formulation = self._umdo_formulation
        settings = umdo_formulation._settings
        compute_samples = umdo_formulation.compute_samples
        problem = self.__mc_problem
        if settings.regressor_settings is not None:
            compute_samples(problem, use_regressor_doe=True)
            samples = problem.to_dataset(export_gradients=True)
            problem.reset()
            regressor_settings = settings.regressor_settings
            regressor = RegressorFactory().create(
                regressor_settings.__class__.__name__.rsplit("_Settings", 1)[0],
                samples,
                settings=regressor_settings,
            )
            regressor.learn()

        compute_samples(problem)
        doe = umdo_formulation.doe_algo.samples
        # The outputs are read at the samples generated by the DOE algorithm,
        # rather than from their histories,
        # so that their samples are aligned with the predictions at these samples.
        data, name_to_mask = get_doe_samples(problem, doe, estimate_jacobian=False)
        # An output missing at all the samples has no entry in the data.
        functions = [f for f in self.__problem.functions if f.name in data]
        uncertain_space = umdo_formulation.uncertain_space
        # The predictions at the large sample are computed
        # only for the outputs whose statistics use them.
        output_names = umdo_formulation._output_names_using_large_sample
        if settings.regressor_settings is None:
            input_variance = self.__input_variance
            mean_input_value = self.__input_mean
            centered_doe = doe - mean_input_value
            if output_names:
                centered_large_doe = umdo_formulation._large_sample - mean_input_value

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
                if output_name in output_names:
                    data[_large_doe_pred_template.format(output_name)] = (
                        mean + centered_large_doe @ jac.T
                    )
        else:
            doe_pred = regressor.predict(uncertain_space.convert_array_to_dict(doe))
            if output_names:
                large_doe_pred = regressor.predict(
                    uncertain_space.convert_array_to_dict(
                        umdo_formulation._large_sample
                    )
                )

            for function in functions:
                output_name = function.name
                doe_pred_ = doe_pred[output_name][name_to_mask[output_name]]
                data[_doe_pred_template.format(output_name)] = doe_pred_
                data[_mean_template.format(output_name)] = doe_pred_.mean(0)
                if output_name in output_names:
                    large_doe_pred_ = large_doe_pred[output_name]
                    variance = large_doe_pred_.var(0)
                    data[_large_doe_pred_template.format(output_name)] = large_doe_pred_
                    data[_variance_template.format(output_name)] = variance

        return data

    def _compute_statistic_estimation(self, data: dict[str, RealArray]) -> RealArray:
        output_name = self._output_name
        samples = data.get(output_name)
        self._check_n_samples(self._get_n_samples(samples), False)
        mean_name = _mean_template.format(output_name)
        if mean_name not in data:
            msg = (
                f"The statistics of {output_name} cannot be estimated, "
                f"as the evaluation of {output_name} or of its Jacobian failed "
                "at the mean of the uncertain variables."
            )
            raise ValueError(msg)

        return self._statistic_estimator.estimate_statistic(
            samples,
            data[mean_name],
            data.get(_variance_template.format(output_name)),
            data[_doe_pred_template.format(output_name)],
            data.get(_large_doe_pred_template.format(output_name)),
        )
