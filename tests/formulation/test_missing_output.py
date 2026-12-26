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
"""Tests for the outputs that the regressors of the formulations cannot learn."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from gemseo.discipline import AnalyticDiscipline
from gemseo.doe import CustomDOE_Settings
from gemseo.formulation import DisciplinaryOpt_Settings
from gemseo.machine_learning import PCERegressor_Settings
from gemseo.machine_learning import RBFRegressor_Settings
from gemseo.space import DesignSpace
from gemseo.space import RandomSpace
from gemseo.uncertainty.distribution import OTUniformDistribution_Settings
from gemseo.util.testing.helper import assert_exception
from numpy import array
from numpy import linspace
from numpy.testing import assert_allclose

from gemseo_umdo.formulation.control_variate_settings import ControlVariate_Settings
from gemseo_umdo.formulation.pce_settings import PCE_Settings
from gemseo_umdo.formulation.surrogate_settings import Surrogate_Settings
from gemseo_umdo.scenario.mdo import UMDOScenario
from tests.formulation.conftest import make_g_fail

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from gemseo_umdo.formulation.core.base import BaseUMDOFormulation
    from gemseo_umdo.formulation.core.base_settings import BaseUMDOFormulationSettings

_doe_samples = linspace(-0.9, 0.9, 10)[:, None]
_regressor_doe_samples = linspace(-0.95, 0.95, 10)[:, None]


def _create_surrogate_settings(output_names: Sequence[str]) -> Surrogate_Settings:
    return Surrogate_Settings(
        doe_algo_settings=CustomDOE_Settings(samples=_doe_samples),
        regressor_settings=RBFRegressor_Settings(output_names=output_names),
        quality_threshold={"g": 0.5},
    )


def _create_pce_settings(output_names: Sequence[str]) -> PCE_Settings:
    return PCE_Settings(
        doe_algo_settings=CustomDOE_Settings(samples=_doe_samples),
        regressor_settings=PCERegressor_Settings(output_names=output_names),
        quality_threshold={"g": 0.5},
        approximate_statistics_jacobians=True,
    )


def _create_control_variate_settings(
    output_names: Sequence[str],
) -> ControlVariate_Settings:
    return ControlVariate_Settings(
        doe_algo_settings=CustomDOE_Settings(samples=_doe_samples),
        regressor_doe_algo_settings=CustomDOE_Settings(samples=_regressor_doe_samples),
        regressor_settings=RBFRegressor_Settings(output_names=output_names),
    )


@pytest.fixture(
    params=[
        _create_surrogate_settings,
        _create_pce_settings,
        _create_control_variate_settings,
    ],
    ids=["surrogate", "pce", "control_variate"],
)
def create_settings(
    request,
) -> Callable[[Sequence[str]], BaseUMDOFormulationSettings]:
    """The function creating the settings from the `output_names` of the regressor."""
    return request.param


def _create_formulation(settings: BaseUMDOFormulationSettings) -> BaseUMDOFormulation:
    """Create a formulation to estimate the means of `f` and `g`.

    Args:
        settings: The settings of the U-MDO formulation.

    Returns:
        The U-MDO formulation.
    """
    design_space = DesignSpace()
    design_space.add_variable("x", lower_bound=-5.0, upper_bound=5.0, value=0.0)
    uncertain_space = RandomSpace()
    uncertain_space.add_variable(
        "u", OTUniformDistribution_Settings(minimum=-1.0, maximum=1.0)
    )
    scenario = UMDOScenario(
        [AnalyticDiscipline({"f": "(x+u)**2", "g": "(x-u)**2"})],
        design_space,
        uncertain_space,
        statistic_estimation_settings=settings,
        formulation_settings=DisciplinaryOpt_Settings(),
    )
    scenario.add_objective("f", "Mean")
    scenario.add_observable("g", "Mean")
    return scenario.formulation


def test_missing_output(create_settings, monkeypatch, snapshot):
    """Check that an output missing at all the samples only stops its statistics."""
    settings = create_settings(["f", "g"])
    formulation = _create_formulation(settings)
    reference = _create_formulation(settings)
    make_g_fail(monkeypatch, formulation)
    x = array([2.0])
    assert_allclose(
        formulation.problem.objective.evaluate(x),
        reference.problem.objective.evaluate(x),
        rtol=1e-6,
    )
    with assert_exception(ValueError, snapshot):
        formulation.problem.observables[0].evaluate(x)


def test_missing_output_at_first_point(create_settings, monkeypatch):
    """Check that an output missing at a design point is learned at the next one."""
    settings = create_settings(["f", "g"])
    formulation = _create_formulation(settings)
    reference = _create_formulation(settings)
    with monkeypatch.context() as context:
        make_g_fail(context, formulation)
        formulation.problem.objective.evaluate(array([2.0]))

    x = array([1.0])
    assert_allclose(
        formulation.problem.observables[0].evaluate(x),
        reference.problem.observables[0].evaluate(x),
        rtol=1e-6,
    )
    if hasattr(formulation, "threshold"):
        assert formulation.threshold == {"f": array([0.8]), "g": array([0.5])}


def test_missing_output_jacobian(monkeypatch, snapshot):
    """Check the Jacobians of the statistics with an output missing at all samples."""
    settings = _create_pce_settings(["f", "g"])
    formulation = _create_formulation(settings)
    reference = _create_formulation(settings)
    make_g_fail(monkeypatch, formulation)
    x = array([2.0])
    assert_allclose(
        formulation.problem.objective.jac(x),
        reference.problem.objective.jac(x),
        rtol=1e-6,
    )
    with assert_exception(ValueError, snapshot):
        formulation.problem.observables[0].jac(x)


def test_no_output_to_learn(create_settings, monkeypatch, snapshot):
    """Check the error raised when all the outputs to be learned are missing."""
    formulation = _create_formulation(create_settings(["g"]))
    make_g_fail(monkeypatch, formulation)
    with assert_exception(ValueError, snapshot):
        formulation.problem.observables[0].evaluate(array([2.0]))


def test_output_missing_at_training_samples_only(monkeypatch, snapshot):
    """Check ControlVariate when an output is missing in the training dataset only."""
    settings = _create_control_variate_settings(["f", "g"])
    formulation = _create_formulation(settings)
    reference = _create_formulation(settings)
    make_g_fail(monkeypatch, formulation, _regressor_doe_samples.ravel())
    x = array([2.0])
    assert_allclose(
        formulation.problem.objective.evaluate(x),
        reference.problem.objective.evaluate(x),
        rtol=1e-6,
    )
    with assert_exception(ValueError, snapshot):
        formulation.problem.observables[0].evaluate(x)


def test_unknown_output(create_settings):
    """Check that an unknown name in `output_names` still raises an error."""
    formulation = _create_formulation(create_settings(["f", "unknown"]))
    with pytest.raises(KeyError, match="unknown"):
        formulation.problem.objective.evaluate(array([2.0]))


def test_unknown_output_in_threshold():
    """Check that an unknown name in the quality threshold still raises an error."""
    settings = _create_surrogate_settings(["f", "g"])
    settings.quality_threshold = {"unknown": 0.5}
    formulation = _create_formulation(settings)
    with pytest.raises(KeyError, match="unknown"):
        formulation.problem.objective.evaluate(array([2.0]))
