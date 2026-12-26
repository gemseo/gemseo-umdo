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
"""Tools for the regressors trained by the statistic functions."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import TypeVar

from gemseo.machine_learning.regression.model.factory import RegressorFactory

if TYPE_CHECKING:
    from gemseo.core.problem.evaluation import EvaluationProblem
    from gemseo.dataset import IODataset
    from gemseo.machine_learning.regression.core.base_regressor import BaseRegressor
    from gemseo.machine_learning.regression.core.base_regressor_settings import (
        BaseRegressorSettings,
    )

_RegressorSettingsT = TypeVar("_RegressorSettingsT", bound="BaseRegressorSettings")


def train_regressor(
    regressor_settings: BaseRegressorSettings,
    samples: IODataset,
    problem: EvaluationProblem,
) -> BaseRegressor:
    """Train a regressor from the outputs available in the training samples.

    Args:
        regressor_settings: The settings of the regressor.
        samples: The training samples.
        problem: The problem evaluated at the training samples.

    Returns:
        The trained regressor.

    Raises:
        ValueError: When all the outputs to be learned
            are missing at all the training samples.
    """
    regressor = RegressorFactory().create(
        regressor_settings.target_class_name,
        samples,
        settings=_discard_missing_outputs(regressor_settings, samples, problem),
    )
    regressor.learn()
    return regressor


def _discard_missing_outputs(
    regressor_settings: _RegressorSettingsT,
    samples: IODataset,
    problem: EvaluationProblem,
) -> _RegressorSettingsT:
    """Discard the outputs missing at all the training samples from the settings.

    Args:
        regressor_settings: The settings of the regressor.
        samples: The training samples.
        problem: The problem evaluated at the training samples.

    Returns:
        The settings of the regressor,
        whose `output_names` does not include the outputs of the problem
        that are missing at all the training samples.
        The original settings are left unchanged,
        as these outputs can be available at the next sampling.

    Raises:
        ValueError: When all the outputs to be learned
            are missing at all the training samples.
    """
    output_names = regressor_settings.output_names
    if not output_names:
        # The regressor learns all the outputs of the training samples.
        return regressor_settings

    # A name that is not an output of the problem is kept
    # so that the regressor raises an error.
    missing_names = set(problem.function_names).difference(samples.output_names)
    available_names = [name for name in output_names if name not in missing_names]
    if len(available_names) == len(output_names):
        return regressor_settings

    if not available_names:
        # The regressor would learn all the outputs from an empty list.
        msg = (
            "The regressor cannot be trained, "
            f"as none of the outputs to be learned ({', '.join(output_names)}) "
            "is available at any training sample, "
            "e.g. because their evaluation failed."
        )
        raise ValueError(msg)

    return regressor_settings.model_copy(update={"output_names": available_names})


def create_unlearned_output_error(
    output_name: str, jacobian: bool = False
) -> ValueError:
    """Create the error to raise when the regressor has not learned an output.

    Args:
        output_name: The name of the output.
        jacobian: Whether to estimate the Jacobian of the statistics.

    Returns:
        The error.
    """
    statistics = "Jacobian of the statistics" if jacobian else "statistics"
    msg = (
        f"The {statistics} of {output_name} cannot be estimated, "
        f"as the regressor has not learned {output_name}, "
        "e.g. because its evaluation failed at all the training samples "
        "or because the output_names of the regressor settings do not include it."
    )
    return ValueError(msg)
