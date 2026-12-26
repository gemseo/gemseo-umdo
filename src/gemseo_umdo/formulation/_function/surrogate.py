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
from typing import Final
from typing import TypeVar

from gemseo.machine_learning.regression.model.factory import RegressorFactory
from numpy import full
from numpy import isnan
from numpy import nan

from gemseo_umdo.formulation._function.base import BaseStatisticFunction

if TYPE_CHECKING:
    from gemseo.machine_learning.regression.core.base_regressor import BaseRegressor
    from gemseo.util.typing import RealArray

    from gemseo_umdo.formulation.surrogate import Surrogate

logger = logging.getLogger(__name__)

SurrogateT = TypeVar("SurrogateT", bound="Surrogate")

_qualities_name: Final[str] = "__qualities__"
"""The name of the qualities of the regressor in the cached data."""


class StatisticFunctionForSurrogate(BaseStatisticFunction[SurrogateT]):
    """A function to compute a statistic from `Surrogate`."""

    def _compute_statistic_estimation(self, data: dict[str, RealArray]) -> RealArray:
        return self._statistic_estimator.estimate_statistic(data[self._output_name])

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
        output_samples[_qualities_name] = self._log_regressor_quality(
            regressor, input_data
        )
        return output_samples

    def _log_regressor_quality(
        self, regressor: BaseRegressor, input_data: RealArray
    ) -> dict[str, RealArray]:
        """Log the quality of the regressor and make the database store it.

        Args:
            regressor: The regressor.
            input_data: The input point at which the regressor has been trained.

        Returns:
            The qualities of the regressor for the different output variables.
        """
        surrogate_formulation = self._umdo_formulation
        quality = surrogate_formulation.quality(regressor)
        names_to_learning_measures = quality.compute_learning_measure(as_dict=True)
        logger.info("        %s", quality.__class__.__name__)
        quality_cv_options = self.__get_quality_cv_options(
            len(regressor.learning_samples_indices)
        )
        threshold = surrogate_formulation.threshold
        cv_threshold = surrogate_formulation.cv_threshold
        # An undefined measure, e.g. R2 with a single training sample,
        # can be a scalar NaN shared by all the outputs
        # instead of one NaN per output component.
        names_to_learning_measures = {
            name: measure
            if measure.size == threshold[name].size
            else full(threshold[name].size, nan)
            for name, measure in names_to_learning_measures.items()
        }
        # A new dictionary is used for each regressor
        # so as not to keep the quality of an output
        # that a previous regressor has learned but this one has not.
        names_to_qualities = {}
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
                    train_is_bad, train_text = self.__assess_quality(
                        l_measure_i, thresh[index]
                    )
                    cv_is_bad, cv_text = self.__assess_quality(
                        t_measure_i, cv_thresh[index]
                    )
                    if train_is_bad or cv_is_bad:
                        level = logging.WARNING
                    else:
                        level = logging.INFO
                    logger.log(
                        level,
                        "            %s[%s]: %s (learning) - %s (test)",
                        output_name,
                        index,
                        train_text,
                        cv_text,
                    )
        else:
            for output_name, learning_measure in names_to_learning_measures.items():
                thresh = threshold[output_name]
                names_to_qualities[f"{output_name}_learning_quality"] = learning_measure
                for index, l_measure_i in enumerate(learning_measure):
                    train_is_bad, train_text = self.__assess_quality(
                        l_measure_i, thresh[index]
                    )
                    logger.log(
                        logging.WARNING if train_is_bad else logging.INFO,
                        "            %s[%s]: %s (learning)",
                        output_name,
                        index,
                        train_text,
                    )

        # Declare the qualities as outputs of the listener
        # so that the problem exports them to a dataset.
        database = surrogate_formulation.problem.database
        database.add_new_iter_listener(
            surrogate_formulation._store_regressor_qualities,
            output_names=[
                name
                for name in names_to_qualities
                if name not in database.listener_output_names
            ],
        )
        # The listener is only called when the first output is stored at a point,
        # so the qualities are stored here when this has already happened,
        # e.g. when a gradient approximated by centered differences is stored first.
        # Otherwise, the point is left out of the database,
        # as it can be a point perturbed to approximate a gradient.
        if database.get(input_data):
            database.store(input_data, names_to_qualities)

        return names_to_qualities

    def __assess_quality(self, measure: float, threshold: float) -> tuple[bool, str]:
        """Assess the quality of the regressor for an output component.

        Args:
            measure: The quality measure.
            threshold: The quality threshold.

        Returns:
            Whether the quality is bad or undefined,
            and the text comparing the measure with the threshold.
        """
        if isnan(measure):
            return True, "undefined"

        umdo_formulation = self._umdo_formulation
        is_bad = umdo_formulation.is_surrogate_quality_bad(measure, threshold)
        operator = umdo_formulation.quality_operators[int(is_bad)]
        return is_bad, f"{measure}{operator}{threshold}"

    def __get_quality_cv_options(self, n_samples: int) -> dict[str, bool | int | None]:
        """Return the options of the cross-validation suited to the training samples.

        The cross-validation requires at least one sample per fold,
        as many regressors cannot predict from an empty fold.

        Args:
            n_samples: The number of training samples.

        Returns:
            The options of the cross-validation,
            with at most as many folds as training samples;
            if empty, do not use the cross-validation.
        """
        options = self._umdo_formulation.quality_cv_options
        if not options or n_samples >= options["n_folds"]:
            return options

        if n_samples == 1:
            logger.warning(
                "        The cross-validation of the regressor is skipped, "
                "as it requires at least 2 training samples while there is only 1."
            )
            return {}

        logger.warning(
            "        The cross-validation of the regressor uses %s folds "
            "instead of %s, as there are only %s training samples.",
            n_samples,
            options["n_folds"],
            n_samples,
        )
        return {**options, "n_folds": n_samples}
