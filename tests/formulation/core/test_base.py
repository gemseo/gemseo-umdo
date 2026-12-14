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
from __future__ import annotations

import sys
from collections import Counter
from copy import deepcopy
from importlib import import_module
from textwrap import dedent
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import Final
from unittest import mock

import pytest
from gemseo.core.function.array_function import ArrayFunction
from gemseo.doe import CustomDOE_Settings
from gemseo.formulation import MDF_Settings
from gemseo.machine_learning import FCERegressor_Settings
from gemseo.mda import MDAChain_Settings
from gemseo.mda import MDAGaussSeidel_Settings
from gemseo.optimization import OptimizationProblem
from gemseo.space import RandomSpace
from gemseo.uncertainty.distribution import OTNormalDistribution_Settings
from gemseo.uncertainty.distribution import SPNormalDistribution_Settings
from gemseo.util.testing.helper import assert_exception
from numpy import array
from numpy import array_equal
from numpy.testing import assert_almost_equal
from numpy.testing import assert_equal

from gemseo_umdo.formulation.control_variate_settings import ControlVariate_Settings
from gemseo_umdo.formulation.core.base import BaseUMDOFormulation
from gemseo_umdo.formulation.core.base import _copy_settings
from gemseo_umdo.formulation.estimator.sampling.factory import SamplingEstimatorFactory
from gemseo_umdo.formulation.pce_settings import PCE_Settings
from gemseo_umdo.formulation.sampling_settings import Sampling_Settings
from gemseo_umdo.formulation.surrogate_settings import Surrogate_Settings
from gemseo_umdo.formulation.taylor_polynomial_settings import TaylorPolynomial_Settings
from gemseo_umdo.scenario.mdo import UMDOScenario
from gemseo_umdo.statistic.settings.margin import Margin_Settings
from gemseo_umdo.statistic.settings.quantile import Quantile_Settings
from tests.formulation.conftest import all_settings

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Mapping
    from collections.abc import Sequence
    from types import ModuleType

    from gemseo.discipline import AnalyticDiscipline
    from gemseo.space import DesignSpace

    from gemseo_umdo.formulation.core.base_settings import BaseUMDOFormulationSettings
    from gemseo_umdo.statistic.settings.core.base import BaseStatisticSettings


_with_ot_distribution: Final[pytest.MarkDecorator] = pytest.mark.parametrize(
    "toy_uncertain_space", [OTNormalDistribution_Settings()], indirect=True
)
"""Use an OpenTURNS distribution, as required by some U-MDO formulations, e.g. PCE."""


@pytest.fixture
def mdf_settings() -> MDF_Settings:
    """The settings of the MDF formulation."""
    return MDF_Settings(
        main_mda_settings=MDAChain_Settings(
            inner_mda_settings=MDAGaussSeidel_Settings()
        )
    )


class StatisticFunction(ArrayFunction):
    """A function to compute a statistic."""

    def __init__(  # noqa: D107
        self,
        formulation: BaseUMDOFormulation,
        output_name: str,
        function_type: str,
        statistic_settings: BaseStatisticSettings,
    ) -> None:
        super().__init__(lambda u: array([1.0]), name="func")
        self.mock = f"{output_name}_statistics"
        self.f_type = ArrayFunction.ConstraintType.INEQ
        statistic_estimator = mock.Mock()
        statistic_estimator.factor = 2
        self.statistic_estimator = statistic_estimator


class MyUMDOFormulation(BaseUMDOFormulation):
    """A dummy BaseUMDOFormulation."""

    settings_class: ClassVar[type[Sampling_Settings]] = Sampling_Settings

    def __init__(self, *args, **kwargs):  # noqa: D107
        self._statistic_function_class = StatisticFunction
        self._statistic_factory = SamplingEstimatorFactory()
        super().__init__(*args, **kwargs)


@pytest.fixture
def formulation(toy_disciplines, toy_design_space, mdf_settings, toy_uncertain_space):
    """A dummy formulation with an observable and a constraint."""
    form = MyUMDOFormulation(
        OptimizationProblem(toy_design_space),
        toy_disciplines,
        Sampling_Settings(n_samples=10),
        uncertain_space=toy_uncertain_space,
        mdo_formulation_settings=mdf_settings,
    )
    form.problem.objective = form.create_objective("f", "Mean")
    form.add_constraint("c", Margin_Settings(factor=3.0))
    form.add_observable("o", "Mean")
    return form


def test_uncertain_space(formulation):
    """Check that the uncertain space contains the uncertain variable."""
    assert list(formulation.uncertain_space.variables) == ["u"]


def test_name(formulation):
    """Check the name of the BaseUMDOFormulation."""
    assert formulation.name == "MyUMDOFormulation[MDF]"


def test_objective(formulation):
    """Check the objective function is correctly set."""
    assert formulation.problem.objective.mock == "f_statistics"
    assert formulation.problem.objective.name == "E[f]"


def test_observable(formulation):
    """Check the observable function is correctly set."""
    assert formulation.problem.observables[0].mock == "o_statistics"
    assert formulation.problem.observables[0].name == "E[o]"


def test_constraint(formulation):
    """Check the constraint function is correctly set."""
    opt_problem = formulation.problem
    assert opt_problem.constraints[0].mock == "c_statistics"
    assert opt_problem.constraints[0].name == "Margin[c; 3.0]"


def test_available_statistics(formulation):
    """Check the available statistics returned by a property."""
    assert formulation.available_statistics == [
        "Margin",
        "Mean",
        "Probability",
        "Quantile",
        "StandardDeviation",
        "Variance",
    ]


def test_update_top_level_disciplines(formulation):
    """Check the update of the top-level discipline."""
    formulation.update_top_level_disciplines(array([1, 2, 3]))
    for discipline in formulation.get_top_level_disciplines():
        assert discipline.default_input_data["x0"] == array([1])
        assert discipline.default_input_data["x1"] == array([2])
        assert discipline.default_input_data["x2"] == array([3])


def test_init_sub_formulation(formulation):
    """Check the properties of the MDO formulation."""
    sub_form = formulation.mdo_formulation
    assert sub_form.__class__.__name__ == "MDF"
    assert sub_form.mda.inner_mdas[0].name == "MDAGaussSeidel"
    assert sub_form.disciplines == formulation.disciplines
    assert [o.name for o in sub_form.problem.observables] == ["f", "c", "o"]
    assert list(sub_form.input_space.variables) == ["u"]


def test_multiobjective(toy_disciplines, toy_design_space, toy_uncertain_space):
    """Check the name of the objective function for a multiobjective case."""
    formulation = MyUMDOFormulation(
        OptimizationProblem(toy_design_space),
        toy_disciplines,
        Sampling_Settings(n_samples=10),
        uncertain_space=toy_uncertain_space,
    )
    formulation.problem.objective = formulation.create_objective(["f", "o"], "Mean")
    assert formulation.problem.objective.name == "E[f_o]"


def _execute_margin_scenario(
    disciplines: Sequence[AnalyticDiscipline],
    design_space: DesignSpace,
    uncertain_space: RandomSpace,
    statistic_estimation_settings: BaseUMDOFormulationSettings,
    parameters: Mapping[str, float],
    positive: bool = False,
    maximize: bool = False,
) -> dict[str, Any]:
    """Execute a scenario whose functions are margins.

    Args:
        disciplines: The disciplines.
        design_space: The design space.
        uncertain_space: The uncertain space.
        statistic_estimation_settings: The settings of the U-MDO formulation.
        parameters: The parameters of the margins.
        positive: Whether the inequality constraint is positive.
        maximize: Whether to maximize the objective.

    Returns:
        The last item of the database.
    """
    scenario = UMDOScenario(
        disciplines,
        design_space,
        uncertain_space,
        statistic_estimation_settings=statistic_estimation_settings,
        formulation_settings=MDF_Settings(),
    )
    statistic_settings = Margin_Settings(**parameters)
    scenario.add_objective("f", statistic_settings, minimize=not maximize)
    scenario.add_constraint("c", statistic_settings, positive=positive)
    scenario.add_observable("o", statistic_settings)
    scenario.execute(CustomDOE_Settings(samples=array([[1.0, 1.0, 1.0]])))
    return scenario.formulation.problem.database.last_item


@_with_ot_distribution
@pytest.mark.parametrize(
    ("positive", "constraint_name"),
    [(False, "Margin[c; 3.0]"), (True, "-Margin[c; -3.0]")],
    ids=["negative", "positive"],
)
@pytest.mark.parametrize(
    ("maximize", "objective_name"),
    [(False, "Margin[f; 3.0]"), (True, "-Margin[f; -3.0]")],
    ids=["minimize", "maximize"],
)
def test_margin_objective_and_constraint(
    toy_disciplines,
    toy_design_space,
    toy_uncertain_space,
    statistic_estimation_settings,
    positive,
    constraint_name,
    maximize,
    objective_name,
):
    """Check that a margin objective or inequality constraint is conservative.

    The margin is conservative from below
    for an objective to maximize or a positive constraint;
    the conservative factors are checked by the tests of the settings.
    """
    args = (
        toy_disciplines,
        toy_design_space,
        toy_uncertain_space,
        statistic_estimation_settings,
    )
    last_item = _execute_margin_scenario(
        *args, {"factor": -3.0}, positive=positive, maximize=maximize
    )
    assert objective_name in last_item
    assert constraint_name in last_item


@_with_ot_distribution
def test_margin_observable_default_factor(
    toy_disciplines,
    toy_design_space,
    toy_uncertain_space,
    statistic_estimation_settings,
):
    """Check that the default factor of a margin observable is 2."""
    args = (
        toy_disciplines,
        toy_design_space,
        toy_uncertain_space,
        statistic_estimation_settings,
    )
    reference = _execute_margin_scenario(*args, {"factor": 2.0})
    last_item = _execute_margin_scenario(*args, {})
    assert_equal(last_item["Margin[o; 2.0]"], reference["Margin[o; 2.0]"])


@_with_ot_distribution
def test_margin_observable_negative_factor(
    toy_disciplines,
    toy_design_space,
    toy_uncertain_space,
    statistic_estimation_settings,
):
    """Check that the negative factor of a margin observable is used as is."""
    args = (
        toy_disciplines,
        toy_design_space,
        toy_uncertain_space,
        statistic_estimation_settings,
    )
    reference = _execute_margin_scenario(*args, {"factor": 3.0})
    last_item = _execute_margin_scenario(*args, {"factor": -3.0})
    assert not array_equal(last_item["Margin[o; -3.0]"], reference["Margin[o; 3.0]"])


@pytest.mark.parametrize(
    ("parameters", "name"),
    [({}, "Margin[c; 2.0]"), ({"factor": -3.0}, "Margin[c; -3.0]")],
    ids=["default", "negative"],
)
@pytest.mark.parametrize("positive", [False, True])
def test_margin_equality_constraint(
    toy_disciplines, toy_design_space, toy_uncertain_space, parameters, name, positive
):
    """Check that the factor of a margin equality constraint is used as is."""
    scenario = UMDOScenario(
        toy_disciplines,
        toy_design_space,
        toy_uncertain_space,
        statistic_estimation_settings=Sampling_Settings(n_samples=10),
        formulation_settings=MDF_Settings(),
    )
    scenario.add_constraint(
        "c",
        Margin_Settings(**parameters),
        constraint_type=ArrayFunction.ConstraintType.EQ,
        positive=positive,
    )
    assert scenario.formulation.problem.constraints[-1].name.endswith(name)


def test_unavailable_statistic(formulation, snapshot):
    """Check that an unavailable statistic raises an explicit error."""
    with assert_exception(ValueError, snapshot):
        formulation.add_observable("o", "Foo")


@pytest.mark.parametrize(
    "statistic",
    ["Quantile", Quantile_Settings()],
    ids=["name", "settings"],
)
def test_unsupported_statistic(
    disciplines, design_space, uncertain_space, statistic, snapshot
):
    """Check the error raised for a statistic not supported by a formulation."""
    scenario = UMDOScenario(
        disciplines,
        design_space,
        uncertain_space,
        statistic_estimation_settings=TaylorPolynomial_Settings(),
        formulation_settings=MDF_Settings(),
    )
    with assert_exception(ValueError, snapshot):
        scenario.add_objective("f", statistic)


def _set_factor(settings: Margin_Settings) -> None:
    """Change the factor of the settings of a margin.

    Args:
        settings: The settings of the margin.
    """
    settings.factor = 5.0


def _append_offset(settings: BaseStatisticSettings) -> None:
    """Append an offset to the mutable field of the settings of the user.

    Args:
        settings: The settings of the statistic of the user.
    """
    settings.offsets.append(1.0)


@pytest.mark.parametrize(
    ("is_margin", "is_objective", "change_settings", "function_name"),
    [
        (True, False, _set_factor, "Margin[f; 3.0]"),
        (False, False, _append_offset, "scaled_mean[f; 3.0]"),
        (False, True, _append_offset, "scaled_mean[f; 3.0]"),
    ],
    ids=["margin-observable", "mutable-field-observable", "mutable-field-objective"],
)
def test_settings_changed_after_use(
    disciplines,
    design_space,
    uncertain_space,
    user_statistic_module,
    is_margin,
    is_objective,
    change_settings,
    function_name,
):
    """Check that changing the settings after adding a statistic has no effect.

    The settings are deep-copied,
    even when an objective makes them conservative with a shallow copy.
    """

    def execute(change):
        scenario = UMDOScenario(
            disciplines,
            design_space,
            uncertain_space,
            statistic_estimation_settings=Sampling_Settings(
                n_samples=10, estimate_statistics_iteratively=False
            ),
            formulation_settings=MDF_Settings(),
        )
        settings = (
            Margin_Settings(factor=3.0)
            if is_margin
            else user_statistic_module.ScaledMean_Settings(scale=3.0)
        )
        if is_objective:
            scenario.add_objective("f", settings)
        else:
            scenario.add_objective("f", "Mean")
            scenario.add_observable("f", settings)

        if change:
            change_settings(settings)

        scenario.execute(CustomDOE_Settings(samples=array([[1.0, 1.0, 1.0]])))
        return scenario.formulation.problem.database.last_item[function_name]

    assert_almost_equal(execute(True), execute(False))


_user_statistic_module_name: Final[str] = "user_statistic_for_gemseo_umdo"
"""The name of the module defining a statistic of the user and its estimator."""

_user_iterative_estimator_module_name: Final[str] = (
    "user_iterative_estimator_for_gemseo_umdo"
)
"""The name of the module defining the iterative sampling estimator of the user."""

_user_statistic_module = '''
from __future__ import annotations

from pydantic import Field

from gemseo_umdo.formulation.estimator.sampling.base import BaseSamplingEstimator
from gemseo_umdo.statistic.settings.core.base import BaseStatisticSettings


class ScaledMean_Settings(BaseStatisticSettings):
    """The settings of a shifted and scaled mean."""

    scale: float = 1.0

    offsets: list[float] = Field(default_factory=list)

    def make_conservative(self, from_below):
        # A shallow copy sharing the mutable fields with these settings.
        return self.model_copy(update={"scale": self.scale})


class ScaledMean(BaseSamplingEstimator[ScaledMean_Settings]):
    """Estimator of a shifted and scaled mean."""

    def estimate_statistic(self, samples):
        return self._settings.scale * samples.mean(0) + sum(self._settings.offsets)

    def compute_jacobian(self, samples, jac_samples):
        return self._settings.scale * jac_samples.mean(0)
'''
"""A module defining a statistic of the user and its sampling estimator.

It mirrors the note "Add a statistic" of `docs/user_guide/umdo/index.md`.
"""

_user_iterative_estimator_module = f'''
from __future__ import annotations

from numpy import array
from openturns import IterativeMoments

from gemseo_umdo.formulation.estimator.iterative_sampling.base import (
    BaseIterativeSamplingEstimator,
)
from {_user_statistic_module_name} import ScaledMean_Settings


class ScaledMean(BaseIterativeSamplingEstimator[ScaledMean_Settings]):
    """Iterative estimator of a shifted and scaled mean."""

    can_compute_jacobian = True

    def _create_estimator(self, size):
        self._estimator = IterativeMoments(1, size)

    def _create_jac_estimator(self, size):
        self._jac_estimator = IterativeMoments(1, size)

    def _get_estimation(self):
        settings = self._settings
        mean = array(self._estimator.getMean())
        return settings.scale * mean + sum(settings.offsets)

    def _get_estimation_jacobian(self):
        return self._settings.scale * array(self._jac_estimator.getMean())
'''
"""A module defining the iterative sampling estimator of the user."""


@pytest.fixture
def user_statistic_module(tmp_wd, monkeypatch, reset_factory) -> ModuleType:
    """A module of the user defining a statistic, found through GEMSEO_PATH.

    A second module defines its iterative sampling estimator,
    whose class has the same name as the sampling estimator.
    The modules are removed from the imported modules after the test.
    """
    module_names = (_user_statistic_module_name, _user_iterative_estimator_module_name)
    for module_name, module in zip(
        module_names,
        (_user_statistic_module, _user_iterative_estimator_module),
        strict=True,
    ):
        (tmp_wd / f"{module_name}.py").write_text(dedent(module))

    monkeypatch.setenv("GEMSEO_PATH", str(tmp_wd))
    monkeypatch.syspath_prepend(str(tmp_wd))
    yield import_module(_user_statistic_module_name)
    for module_name in module_names:
        sys.modules.pop(module_name, None)


@pytest.mark.parametrize(
    "estimate_statistics_iteratively", [False, True], ids=["at_once", "iteratively"]
)
@pytest.mark.parametrize(
    ("use_name", "scale", "objective_name"),
    [(False, 3.0, "scaled_mean[f; 3.0]"), (True, 1.0, "scaled_mean[f; 1.0]")],
    ids=["settings", "name"],
)
def test_user_statistic(
    disciplines,
    design_space,
    uncertain_space,
    user_statistic_module,
    use_name,
    scale,
    objective_name,
    estimate_statistics_iteratively,
):
    """Check that a user can add a statistic with its settings and estimators.

    The statistic can be set by its settings or by its name for its default settings,
    and estimated by sampling at once or iteratively.
    """

    def execute(statistic_settings):
        scenario = UMDOScenario(
            disciplines,
            design_space,
            uncertain_space,
            statistic_estimation_settings=Sampling_Settings(
                n_samples=10,
                estimate_statistics_iteratively=estimate_statistics_iteratively,
            ),
            formulation_settings=MDF_Settings(),
        )
        scenario.add_objective("f", statistic_settings)
        scenario.execute(CustomDOE_Settings(samples=array([[1.0, 1.0, 1.0]])))
        return scenario.formulation.problem

    problem = execute(
        "ScaledMean"
        if use_name
        else user_statistic_module.ScaledMean_Settings(scale=scale)
    )
    reference_problem = execute("Mean")
    assert problem.objective.name == objective_name
    assert_almost_equal(
        problem.database.last_item[objective_name],
        scale * reference_problem.database.last_item["E[f]"],
    )
    assert_almost_equal(
        problem.objective.jac(array([1.0, 1.0, 1.0])),
        scale * reference_problem.objective.jac(array([1.0, 1.0, 1.0])),
    )


def _get_ids(settings: Iterable[BaseUMDOFormulationSettings]) -> list[str]:
    """Return the test ids of settings from the names of their formulations.

    Args:
        settings: The settings of U-MDO formulations.

    Returns:
        The names of the formulations,
        with a suffix numbering the settings of a formulation appearing several times.
    """
    names = [settings_.target_class_name for settings_ in settings]
    counts = Counter(names)
    indices = Counter()
    ids = []
    for name in names:
        if counts[name] == 1:
            ids.append(name)
        else:
            ids.append(f"{name}{indices[name]}")
            indices[name] += 1

    return ids


@pytest.mark.parametrize(
    ("settings", "distribution_settings_class"),
    [
        *(
            pytest.param(settings, SPNormalDistribution_Settings, id=id_)
            for settings, id_ in zip(all_settings, _get_ids(all_settings), strict=True)
        ),
        pytest.param(
            Sampling_Settings(n_samples=10, samples_directory_path="samples"),
            SPNormalDistribution_Settings,
            id="samples_directory_path",
        ),
        # A functional chaos expansion requires OpenTURNS distributions.
        *(
            pytest.param(
                settings,
                OTNormalDistribution_Settings,
                id=f"{settings.target_class_name}_FCE",
            )
            for settings in (
                PCE_Settings(n_samples=20, regressor_settings=FCERegressor_Settings()),
                ControlVariate_Settings(
                    n_samples=10, regressor_settings=FCERegressor_Settings()
                ),
                Surrogate_Settings(
                    n_samples=20, regressor_settings=FCERegressor_Settings()
                ),
            )
        ),
    ],
)
def test_settings_of_the_user_unchanged(
    disciplines, design_space, settings, distribution_settings_class, tmp_wd
):
    """Check that a U-MDO formulation reads the settings of the user without change.

    The statistics are estimated at two design points,
    so that the sequential sampling varies its number of samples,
    with their Jacobians when the formulation can estimate them.
    """
    uncertain_space = RandomSpace()
    for name, mu in (("u", 1.0), ("u1", 2.0), ("u2", 3.0)):
        uncertain_space.add_variable(name, distribution_settings_class(mu=mu))

    # The fields are copied deeply,
    # except n_samples_increment which is shared
    # as a callable has no equality operator.
    expected_settings = settings.model_copy(
        update={
            name: deepcopy(value)
            for name, value in settings
            if name != "n_samples_increment"
        }
    )
    # ControlVariate and Surrogate cannot estimate the Jacobians.
    eval_jac = type(settings) not in {ControlVariate_Settings, Surrogate_Settings}
    scenario = UMDOScenario(
        disciplines,
        design_space,
        uncertain_space,
        statistic_estimation_settings=settings,
        formulation_settings=MDF_Settings(),
    )
    scenario.add_objective("f", "Mean")
    scenario.add_constraint("c", "Margin")
    scenario.execute(
        CustomDOE_Settings(
            samples=array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]),
            eval_jac=eval_jac,
        )
    )
    assert scenario.formulation._settings is not settings
    assert settings == expected_settings


def test_copy_settings():
    """Check that the settings are copied with their nested settings.

    The fields set by the user are those of the original settings.
    """
    settings = Sampling_Settings()
    settings_copy = _copy_settings(settings)
    assert settings_copy is not settings
    assert settings_copy.doe_algo_settings is not settings.doe_algo_settings
    assert settings_copy == settings
    assert settings_copy.model_fields_set == set()
