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
"""A function to compute a statistic from `Surrogate`.

See also [Surrogate][gemseo_umdo.formulation.surrogate.Surrogate].
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from typing import Any
from typing import TypeVar

from gemseo.machine_learning.regression.model.factory import RegressorFactory

from gemseo_umdo.formulation._function.base import BaseStatisticFunction
from gemseo_umdo.formulation._function.doe_sample import get_unlearned_output_message

if TYPE_CHECKING:
    from collections.abc import Container

    from gemseo.core.problem.database import DatabaseKeyType
    from gemseo.machine_learning.regression.core.base_regressor import BaseRegressor
    from gemseo.util.typing import RealArray

    from gemseo_umdo.formulation._function.base import UMDOFormulationT
    from gemseo_umdo.formulation.surrogate import Surrogate
    from gemseo_umdo.statistic.settings.core.base import BaseStatisticSettings

logger = logging.getLogger(__name__)

SurrogateT = TypeVar("SurrogateT", bound="Surrogate")


class StatisticFunctionForSurrogate(BaseStatisticFunction[SurrogateT]):
    """A function to compute a statistic from `Surrogate`."""

    __output_names_to_qualities: dict[str, RealArray]
    """The surrogate model quality for the different output variables."""

    def __init__(
        self,
        umdo_formulation: UMDOFormulationT,
        output_name: str,
        function_type: BaseStatisticFunction.FunctionType,
        statistic_settings: BaseStatisticSettings,
    ) -> None:
        super().__init__(
            umdo_formulation,
            output_name,
            function_type,
            statistic_settings,
        )
        self.__output_names_to_qualities = {}

    def _compute_statistic_estimation(self, data: dict[str, RealArray]) -> RealArray:
        self._check_learned_output(data, with_gradient=False)
        return self._statistic_estimator.estimate_statistic(data[self._output_name])

    def _check_learned_output(
        self, learned_output_names: Container[str], *, with_gradient: bool
    ) -> None:
        """Check that the regressor has learned the output of interest.

        Args:
            learned_output_names: The names of the outputs learned by the regressor.
            with_gradient: Whether the regressor learns from the gradients.

        Raises:
            ValueError: When the regressor has not learned the output of interest,
                as it, or its gradient if required,
                is missing at all the samples used to train it.
        """
        if self._output_name not in learned_output_names:
            msg = get_unlearned_output_message(
                self._output_name, with_gradient=with_gradient
            )
            raise ValueError(msg)

    def _compute_data_for_statistic_estimation(
        self, input_data: RealArray, estimate_jacobian: bool
    ) -> dict[str, Any]:
        umdo_formulation = self._umdo_formulation
        problem = umdo_formulation.mdo_formulation.problem
        samples = umdo_formulation.compute_samples(problem)
        regressor_settings = umdo_formulation._settings.regressor_settings
        regressor = RegressorFactory().create(
            regressor_settings.__class__.__name__.rsplit("_Settings", 1)[0],
            samples,
            settings=regressor_settings,
        )
        regressor.learn()
        output_samples = regressor.predict(umdo_formulation.input_samples)
        self._log_regressor_quality(regressor, input_data)
        return output_samples

    def _log_regressor_quality(
        self, regressor: BaseRegressor, input_data: RealArray
    ) -> None:
        """Log the quality of the regressor.

        Args:
            regressor: The regressor.
            input_data: The input point.
        """
        surrogate_formulation = self._umdo_formulation
        quality = surrogate_formulation.quality(regressor)
        names_to_learning_measures = quality.compute_learning_measure(as_dict=True)
        logger.info("        %s", quality.__class__.__name__)
        quality_cv_options = surrogate_formulation.quality_cv_options
        is_surrogate_quality_bad = surrogate_formulation.is_surrogate_quality_bad
        quality_operators = surrogate_formulation.quality_operators
        threshold = surrogate_formulation.threshold
        cv_threshold = surrogate_formulation.cv_threshold
        names_to_qualities = self.__output_names_to_qualities
        if quality_cv_options:
            names_to_test_measures = quality.compute_cross_validation_measure(
                as_dict=True, **quality_cv_options
            )
            for output_name, learning_measure in names_to_learning_measures.items():
                test_measure = names_to_test_measures[output_name]
                thresh = threshold[output_name]
                cv_thresh = cv_threshold[output_name]
                names_to_qualities[f"{output_name}_learning_quality"] = learning_measure
                names_to_qualities[f"{output_name}_test_quality"] = test_measure
                for index, l_measure_i in enumerate(learning_measure):
                    t_measure_i = test_measure[index]
                    train_is_bad = is_surrogate_quality_bad(l_measure_i, thresh[index])
                    cv_is_bad = is_surrogate_quality_bad(t_measure_i, cv_thresh[index])
                    if train_is_bad or cv_is_bad:
                        level = logging.WARNING
                    else:
                        level = logging.INFO
                    logger.log(
                        level,
                        "            %s[%s]: %s%s%s (learning) - %s%s%s (test)",
                        output_name,
                        index,
                        l_measure_i,
                        quality_operators[int(train_is_bad)],
                        thresh[index],
                        t_measure_i,
                        quality_operators[int(cv_is_bad)],
                        cv_thresh[index],
                    )
        else:
            for output_name, learning_measure in names_to_learning_measures.items():
                thresh = threshold[output_name]
                names_to_qualities[f"{output_name}_learning_quality"] = learning_measure
                for index, l_measure_i in enumerate(learning_measure):
                    train_is_bad = is_surrogate_quality_bad(l_measure_i, thresh[index])
                    logger.log(
                        logging.WARNING if train_is_bad else logging.INFO,
                        "            %s[%s]: %s%s%s (learning)",
                        output_name,
                        index,
                        l_measure_i,
                        quality_operators[int(train_is_bad)],
                        thresh[index],
                    )

        # Declare the qualities as outputs of the listener
        # so that the problem exports them to a dataset.
        database = surrogate_formulation.problem.database
        database.add_new_iter_listener(
            self._store_surrogate_model_quality,
            output_names=[
                name
                for name in names_to_qualities
                if name not in database.listener_output_names
            ],
        )

    def _store_surrogate_model_quality(self, input_data: DatabaseKeyType) -> None:
        """Store the quality of the surrogate model in the database.

        Args:
            input_data: The input point.
        """
        self._umdo_formulation.problem.database.store(
            input_data, self.__output_names_to_qualities
        )
