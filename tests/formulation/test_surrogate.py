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

import logging
from typing import TYPE_CHECKING
from typing import Final

import pytest
from gemseo import execute_algo
from gemseo.discipline import AnalyticDiscipline
from gemseo.doe import CustomDOE_Settings
from gemseo.doe import MC_Settings
from gemseo.doe import OT_HALTON_Settings
from gemseo.doe.factory import DOELibraryFactory
from gemseo.doe.openturns.openturns import OpenTURNS
from gemseo.enum import UniformDistribution
from gemseo.formulation import DisciplinaryOpt_Settings
from gemseo.machine_learning import LinearRegressor_Settings
from gemseo.machine_learning import OTGaussianProcessRegressor_Settings
from gemseo.machine_learning import PCERegressor_Settings
from gemseo.machine_learning import RBFRegressor_Settings
from gemseo.machine_learning.regression.model import RBFRegressor
from gemseo.optimization import OptimizationProblem
from gemseo.problem.uncertainty.ishigami import IshigamiDiscipline
from gemseo.problem.uncertainty.ishigami import IshigamiProblem
from gemseo.space import DesignSpace
from gemseo.space import RandomSpace
from gemseo.uncertainty.distribution import OTUniformDistribution_Settings
from gemseo.uncertainty.distribution import SPNormalDistribution_Settings
from gemseo.util.seeder import seed
from gemseo.util.testing.helper import assert_exception
from numpy import array
from numpy import linspace
from numpy import nan
from numpy.testing import assert_allclose
from numpy.testing import assert_almost_equal
from numpy.testing import assert_equal
from pydantic import ValidationError
from scipy.stats import norm

from gemseo_umdo.formulation.pce_settings import PCE_Settings
from gemseo_umdo.formulation.surrogate import Surrogate
from gemseo_umdo.formulation.surrogate_settings import Surrogate_Settings
from gemseo_umdo.scenario.mdo import UMDOScenario
from gemseo_umdo.statistic.settings.margin import Margin_Settings
from gemseo_umdo.statistic.settings.probability import Probability_Settings
from gemseo_umdo.statistic.settings.quantile import Quantile_Settings

if TYPE_CHECKING:
    from gemseo.core.function.collection.observables import Observables
    from gemseo.doe.core.base_doe_settings import BaseDOESettings
    from gemseo.util.typing import RealArray


@pytest.fixture(scope="module")
def ishigami_problem() -> IshigamiProblem:
    return IshigamiProblem(UniformDistribution.OPENTURNS)


@pytest.fixture(scope="module")
def rbf_regressor(ishigami_problem) -> RBFRegressor:
    """A RBF regressor for the Ishigami function."""
    execute_algo(
        ishigami_problem,
        algo_type="doe",
        settings_model=OT_HALTON_Settings(n_samples=20),
    )
    learning_dataset = ishigami_problem.to_dataset()
    learning_dataset.rename_variable("Ishigami", "y")
    regressor = RBFRegressor(learning_dataset)
    regressor.learn()
    return regressor


@pytest.fixture(scope="module")
def samples(ishigami_problem) -> RealArray:
    lib = OpenTURNS("OT_HALTON")
    return lib.sample_space(
        ishigami_problem.input_space, settings=OT_HALTON_Settings(n_samples=20)
    )


@pytest.fixture(scope="module", params=("CustomDOE", "OT_HALTON"))
def doe_settings(request, samples) -> BaseDOESettings:
    if request.param == "CustomDOE":
        return CustomDOE_Settings(samples=samples)

    return OT_HALTON_Settings(n_samples=20)


@pytest.fixture(scope="module")
def umdo_formulation(ishigami_problem, doe_settings):
    """The UMDO formulation."""
    discipline = IshigamiDiscipline()
    formulation = Surrogate(
        OptimizationProblem(DesignSpace()),
        [discipline],
        Surrogate_Settings(regressor_n_samples=10, doe_algo_settings=doe_settings),
        uncertain_space=ishigami_problem.input_space,
        mdo_formulation_settings=DisciplinaryOpt_Settings(),
    )
    formulation.problem.objective = formulation.create_objective("y", "Mean")
    formulation.add_constraint("y", "StandardDeviation")
    formulation.add_observable("y", "Variance")
    formulation.add_observable("y", Margin_Settings(factor=3))
    formulation.add_observable("y", Probability_Settings(greater=False, threshold=0.5))
    return formulation


@pytest.fixture(scope="module")
def output_samples(umdo_formulation, rbf_regressor) -> RealArray:
    """The output samples."""
    uncertain_space = umdo_formulation.uncertain_space
    convert_array_to_dict = uncertain_space.convert_array_to_dict
    doe_algo = DOELibraryFactory().create("MC")
    input_samples = doe_algo.sample_space(
        uncertain_space, settings=MC_Settings(n_samples=10, seed=seed)
    )
    return rbf_regressor.predict(convert_array_to_dict(input_samples))["y"]


@pytest.fixture(scope="module")
def observables(umdo_formulation) -> Observables:
    """The observable functions."""
    return umdo_formulation.problem.observables


def test_output_samples(output_samples):
    """Check the shape of output_samples."""
    assert output_samples.shape == (10, 1)


_x: Final[RealArray] = array([0.0])
"""The design point at which to evaluate the statistics."""


def test_mean(umdo_formulation, output_samples):
    """Check the estimation of the mean from a surrogate-based UMDO formulation."""
    mean = output_samples.mean(0)
    assert_equal(umdo_formulation.problem.objective.evaluate(_x), mean)


def test_standard_deviation(umdo_formulation, output_samples):
    """Check the estimation of the std from a surrogate-based UMDO formulation."""
    std = output_samples.std(0, ddof=1)
    constraint = umdo_formulation.problem.constraints[0]
    assert_equal(constraint.evaluate(_x), std)


def test_variance(observables, output_samples):
    """Check the estimation of the variance from a surrogate-based UMDO formulation."""
    var = output_samples.var(0, ddof=1)
    assert_equal(observables[0].evaluate(_x), var)


def test_margin(observables, output_samples):
    """Check the estimation of a margin from a surrogate-based UMDO formulation."""
    mean = output_samples.mean(0)
    std = output_samples.std(0, ddof=1)
    assert_equal(observables[1].evaluate(_x), mean + 3 * std)


def test_probability(observables, output_samples):
    """Check the estimation of a probability from a surrogate-based UMDO formulation."""
    prob = (output_samples < 0.5).mean(0)
    assert_equal(observables[2].evaluate(_x), prob)


@pytest.mark.parametrize(
    ("statistic_estimation_parameters", "y_opt"),
    [
        ({"n_samples": 20}, 1.9517113683160991),
        ({"n_samples": 20, "regressor_n_samples": 10}, 2.464446895981287),
        (
            {
                "n_samples": 20,
                "regressor_settings": RBFRegressor_Settings(kernel="cubic"),
            },
            1.9870120429785478,
        ),
        (
            {"n_samples": 20, "regressor_settings": LinearRegressor_Settings()},
            1.9935244102531822,
        ),
    ],
)
def test_scenario(quadratic_problem, statistic_estimation_parameters, y_opt):
    """Check the surrogate-based U-MDO formulation in a scenario with a toy case."""
    discipline, design_space, uncertain_space = quadratic_problem
    scenario = UMDOScenario(
        [discipline],
        design_space,
        uncertain_space,
        statistic_estimation_settings=Surrogate_Settings(
            **statistic_estimation_parameters
        ),
        formulation_settings=DisciplinaryOpt_Settings(),
    )
    scenario.add_objective("y", "Mean")
    scenario.execute(CustomDOE_Settings(samples=array([[1.0]])))
    assert_almost_equal(scenario.optimization_result.x_opt, array([1.0]))
    assert_almost_equal(scenario.optimization_result.f_opt, y_opt)
    last_item = scenario.formulation.problem.database.last_item
    assert last_item.keys() == {"y_learning_quality", "y_test_quality", "E[y]"}
    assert last_item["y_learning_quality"].shape == (1,)
    assert last_item["y_test_quality"].shape == (1,)
    dataset = scenario.to_dataset()
    assert {"y_learning_quality", "y_test_quality"} <= set(dataset.variable_names)


def test_quantile():
    """Check the quantile estimated from the samples of the surrogate model."""
    design_space = DesignSpace()
    design_space.add_variable("x", value=1.0)
    uncertain_space = RandomSpace()
    uncertain_space.add_variable("u", SPNormalDistribution_Settings())
    scenario = UMDOScenario(
        [AnalyticDiscipline({"f": "x+u", "c": "x+u", "o": "x+u"})],
        design_space,
        uncertain_space,
        statistic_estimation_settings=Surrogate_Settings(
            n_samples=20,
            regressor_n_samples=10000,
            regressor_settings=LinearRegressor_Settings(),
        ),
        formulation_settings=DisciplinaryOpt_Settings(),
    )
    # The levels are made conservative for the objective and the constraint
    # while the default level is used for the observable.
    scenario.add_objective("f", Quantile_Settings(level=0.1))
    scenario.add_constraint("c", Quantile_Settings(level=0.9), positive=True)
    scenario.add_observable("o", "Quantile")
    scenario.execute(CustomDOE_Settings(samples=array([[1.0]])))
    last_item = scenario.formulation.problem.database.last_item
    assert_allclose(last_item["Q[f; 0.9]"], 1 + norm.ppf(0.9), atol=0.05)
    assert_allclose(last_item["-Q[c; 0.1]"], -1 - norm.ppf(0.1), atol=0.05)
    assert_allclose(last_item["Q[o; 0.95]"], 1 + norm.ppf(0.95), atol=0.05)


def create_scenario(
    settings: Surrogate_Settings, observe_g: bool = True
) -> UMDOScenario:
    """Create a scenario to estimate the means of two outputs.

    Args:
        settings: The settings of the U-MDO formulation.
        observe_g: Whether to observe the mean of the second output.

    Returns:
        The scenario.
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
    if observe_g:
        scenario.add_observable("g", "Mean")
    return scenario


def create_doe_settings(n_samples: int) -> CustomDOE_Settings:
    """Create the settings of a DOE over the uncertain space.

    Args:
        n_samples: The number of samples.

    Returns:
        The settings of the DOE.
    """
    return CustomDOE_Settings(samples=linspace(-0.9, 0.9, n_samples)[:, None])


def evaluate_and_store(problem: OptimizationProblem, x: RealArray) -> None:
    """Evaluate the objective and store an output to notify the listeners.

    Args:
        problem: The optimization problem.
        x: The design point.
    """
    problem.objective.evaluate(x)
    problem.database.store(x, {"output": 1.0})


@pytest.mark.parametrize("settings_class", [Surrogate_Settings, PCE_Settings])
def test_quality_of_unlearned_output(settings_class):
    """Check that the quality of an output not learned at a point is not stored."""
    scenario = create_scenario(
        settings_class(doe_algo_settings=create_doe_settings(10))
    )
    formulation = scenario.formulation

    problem = formulation.problem
    (g,) = [
        function
        for function in formulation.mdo_formulation.problem.functions
        if function.name == "g"
    ]

    def fail(u):
        msg = "g failed."
        raise ValueError(msg)

    evaluate_and_store(problem, array([1.0]))
    # Make g fail at all the samples of the uncertain variable at the second point.
    g.func = fail
    evaluate_and_store(problem, array([2.0]))
    first_item, second_item = problem.database.values()
    f_names = {"f_learning_quality", "f_test_quality"}
    g_names = {"g_learning_quality", "g_test_quality"}
    assert f_names | g_names <= first_item.keys()
    assert f_names <= second_item.keys()
    assert not g_names & second_item.keys()


def test_quality_with_several_statistics():
    """Check the stored qualities when several statistics train the regressor."""
    settings = Surrogate_Settings(
        doe_algo_settings=create_doe_settings(10),
        regressor_settings=LinearRegressor_Settings(),
        quality_cv_compute=False,
    )
    x = array([3.0])

    # The regressor is trained by the mean of f, then by the mean of g
    # and finally by the mean of f again.
    problem = create_scenario(settings).formulation.problem
    (mean_g,) = problem.observables
    problem.objective.evaluate(array([1.0]))
    mean_g.evaluate(array([2.0]))
    evaluate_and_store(problem, x)

    reference_problem = create_scenario(settings).formulation.problem
    evaluate_and_store(reference_problem, x)

    for name in ("f_learning_quality", "g_learning_quality"):
        assert_allclose(
            problem.database[x][name], reference_problem.database[x][name], rtol=1e-12
        )


@pytest.mark.parametrize(
    ("settings_class", "regressor_settings"),
    [
        (Surrogate_Settings, LinearRegressor_Settings()),
        # The degree is lower than that of the outputs
        # so that the quality depends on the design point.
        (PCE_Settings, PCERegressor_Settings(degree=1)),
    ],
    ids=["surrogate", "pce"],
)
def test_quality_with_finite_differences(settings_class, regressor_settings):
    """Check that the stored qualities are not those of a perturbed design point."""
    settings = settings_class(
        doe_algo_settings=create_doe_settings(10),
        regressor_settings=regressor_settings,
        quality_cv_compute=False,
    )
    samples = array([[1.0], [2.0]])
    scenario = create_scenario(settings)
    scenario.set_differentiation_method("finite_differences", 0.5)
    scenario.execute(
        CustomDOE_Settings(samples=samples, eval_jac=True, eval_func=False)
    )
    reference_scenario = create_scenario(settings)
    reference_scenario.execute(CustomDOE_Settings(samples=samples))

    history, reference_history = (
        scenario_.formulation.problem.database.get_function_history
        for scenario_ in (scenario, reference_scenario)
    )
    for name in ("f_learning_quality", "g_learning_quality"):
        assert_allclose(history(name), reference_history(name), rtol=1e-12)


def test_quality_with_centered_differences():
    """Check that no quality is stored at a point where no regressor is trained."""
    scenario = create_scenario(
        Surrogate_Settings(
            doe_algo_settings=create_doe_settings(10),
            regressor_settings=LinearRegressor_Settings(),
            quality_cv_compute=False,
        ),
        # The observable would train a regressor at the design point.
        observe_g=False,
    )
    scenario.set_differentiation_method("centered_differences", 0.5)
    scenario.execute(
        CustomDOE_Settings(samples=array([[1.0]]), eval_jac=True, eval_func=False)
    )
    assert scenario.formulation.problem.database.last_item.keys() == {"@E[f]"}


_late_training_parametrization: Final[pytest.MarkDecorator] = pytest.mark.parametrize(
    "settings",
    [
        settings_class(
            doe_algo_settings=create_doe_settings(10),
            regressor_settings=regressor_settings,
            quality_cv_compute=False,
        )
        for settings_class, regressor_settings in (
            (Surrogate_Settings, LinearRegressor_Settings()),
            # The degree is lower than that of the outputs
            # so that the quality depends on the design point.
            (PCE_Settings, PCERegressor_Settings(degree=1)),
        )
    ],
    ids=["surrogate", "pce"],
)
"""The settings to train a regressor at a point already stored in the database."""


@_late_training_parametrization
def test_quality_with_late_training(settings):
    """Check the qualities when the regressor is trained at an already stored point."""
    scenario = create_scenario(settings, observe_g=False)
    scenario.set_differentiation_method("centered_differences", 0.5)
    # The gradient is stored first, without training a regressor at the design point.
    scenario.execute(
        CustomDOE_Settings(samples=array([[1.0]]), eval_jac=True, eval_func=False)
    )
    problem = scenario.formulation.problem
    x = problem.database.get_x_vect(1)
    problem.objective.evaluate(x)

    reference_problem = create_scenario(settings, observe_g=False).formulation.problem
    evaluate_and_store(reference_problem, x)

    # The perturbed points have no entry in the database.
    assert len(problem.database) == 1
    assert problem.database[x].keys() == {"@E[f]", "E[f]", "f_learning_quality"}
    assert_allclose(
        problem.database[x]["f_learning_quality"],
        reference_problem.database[x]["f_learning_quality"],
        rtol=1e-12,
    )


@_late_training_parametrization
def test_quality_with_several_executions(settings):
    """Check that the qualities are stored at all the points of a second execution."""
    scenario = create_scenario(settings)
    scenario.set_differentiation_method("centered_differences", 0.5)
    reference_scenario = create_scenario(settings)
    for samples in (array([[1.0], [2.0]]), array([[3.0], [4.0]])):
        # The mean of g trains the regressor at a point
        # once the gradient of the mean of f is stored at this point.
        scenario.execute(
            CustomDOE_Settings(samples=samples, eval_jac=True, eval_func=False)
        )
        reference_scenario.execute(CustomDOE_Settings(samples=samples))

    history, reference_history = (
        scenario_.formulation.problem.database.get_function_history
        for scenario_ in (scenario, reference_scenario)
    )
    for name in ("f_learning_quality", "g_learning_quality"):
        assert_allclose(history(name), reference_history(name), rtol=1e-12)


_cv_log_start: Final[str] = "        The cross-validation of the regressor "
"""The start of the warnings about the cross-validation."""


def get_cv_warnings(caplog) -> list[str]:
    """Return the warnings about the cross-validation.

    Args:
        caplog: The fixture capturing the logs.

    Returns:
        The messages of the warnings.
    """
    return [
        message
        for _, level, message in caplog.record_tuples
        if level == logging.WARNING and message.startswith(_cv_log_start)
    ]


_few_samples_parametrization: Final[pytest.MarkDecorator] = pytest.mark.parametrize(
    "settings",
    [
        PCE_Settings(doe_algo_settings=create_doe_settings(4)),
        *(
            Surrogate_Settings(
                doe_algo_settings=create_doe_settings(4),
                regressor_settings=regressor_settings,
            )
            for regressor_settings in (
                LinearRegressor_Settings(),
                RBFRegressor_Settings(),
                OTGaussianProcessRegressor_Settings(),
            )
        ),
    ],
    ids=["pce", "linear", "rbf", "ot_gp"],
)
"""The settings to train different regressors from four samples."""


def execute_scenario_with_folds(
    settings: Surrogate_Settings | PCE_Settings, n_folds: int
) -> UMDOScenario:
    """Execute a scenario at a design point with a given number of folds.

    Args:
        settings: The settings of the U-MDO formulation.
        n_folds: The number of folds of the cross-validation.

    Returns:
        The executed scenario.
    """
    scenario = create_scenario(
        settings.model_copy(update={"quality_cv_n_folds": n_folds})
    )
    scenario.execute(CustomDOE_Settings(samples=array([[1.0]])))
    return scenario


@pytest.mark.parametrize(
    ("n_folds", "warnings"),
    [
        (
            5,
            [
                (
                    f"{_cv_log_start}uses 4 folds instead of 5, "
                    "as there are only 4 training samples."
                )
            ],
        ),
        (4, []),
    ],
    ids=["fewer_samples_than_folds", "as_many_samples_as_folds"],
)
@_few_samples_parametrization
def test_fewer_samples_than_folds_log(caplog, settings, n_folds, warnings):
    """Check that a warning is logged only with fewer samples than folds."""
    execute_scenario_with_folds(settings, n_folds)
    assert get_cv_warnings(caplog) == warnings


@_few_samples_parametrization
def test_fewer_samples_than_folds_storage(settings):
    """Check that the stored qualities are leave-one-out ones with too few samples."""
    item, loo_item = (
        execute_scenario_with_folds(
            settings, n_folds
        ).formulation.problem.database.last_item
        for n_folds in (5, 4)
    )
    assert item.keys() == {
        "E[f]",
        "E[g]",
        "f_learning_quality",
        "f_test_quality",
        "g_learning_quality",
        "g_test_quality",
    }
    for name, value in item.items():
        assert_allclose(value, loo_item[name], rtol=1e-6)


@pytest.mark.parametrize(
    "n_folds", [5, 4], ids=["fewer_samples_than_folds", "as_many_samples_as_folds"]
)
@_few_samples_parametrization
def test_unchanged_quality_cv_options(settings, n_folds):
    """Check that the number of folds of the formulation is left unchanged."""
    scenario = execute_scenario_with_folds(settings, n_folds)
    assert scenario.formulation.quality_cv_options["n_folds"] == n_folds


@pytest.mark.parametrize(
    ("n_samples", "warnings"),
    [
        (10, []),
        (
            1,
            [
                (
                    f"{_cv_log_start}is skipped, "
                    "as it requires at least 2 training samples while there is only 1."
                )
            ],
        ),
    ],
    ids=["enough_samples", "single_sample"],
)
def test_single_sample_log(caplog, n_samples, warnings):
    """Check that a warning is logged only with a single training sample."""
    problem = create_scenario(
        Surrogate_Settings(
            doe_algo_settings=create_doe_settings(n_samples),
            regressor_settings=LinearRegressor_Settings(),
        )
    ).formulation.problem
    evaluate_and_store(problem, array([1.0]))
    assert get_cv_warnings(caplog) == warnings


def test_single_sample_storage():
    """Check that no test quality is stored with a single training sample."""
    formulation = create_scenario(
        Surrogate_Settings(
            doe_algo_settings=create_doe_settings(10),
            regressor_settings=LinearRegressor_Settings(),
        )
    ).formulation
    problem = formulation.problem
    x_1 = array([1.0])
    x_2 = array([2.0])
    # The test qualities of the first regressor must not remain at the second point.
    evaluate_and_store(problem, x_1)
    formulation._settings.doe_algo_settings = create_doe_settings(1)
    evaluate_and_store(problem, x_2)
    assert "f_test_quality" in problem.database[x_1]
    assert problem.database[x_2].keys() == {
        "output",
        "f_learning_quality",
        "g_learning_quality",
    }


def create_problem_with_undefined_quality(x: RealArray) -> OptimizationProblem:
    """Create a problem evaluated with an undefined quality of the regressor.

    Args:
        x: The design point at which to evaluate the problem.

    Returns:
        The problem.
    """
    # The R2 measure is undefined with a single training sample.
    problem = create_scenario(
        Surrogate_Settings(
            doe_algo_settings=create_doe_settings(1),
            regressor_settings=LinearRegressor_Settings(),
            quality_cv_compute=False,
        )
    ).formulation.problem
    evaluate_and_store(problem, x)
    return problem


def test_undefined_quality_log(caplog):
    """Check that an undefined quality is logged as a warning."""
    create_problem_with_undefined_quality(array([1.0]))
    assert [
        message
        for _, level, message in caplog.record_tuples
        if level == logging.WARNING and "(learning)" in message
    ] == [f"            {name}[0]: undefined (learning)" for name in ("f", "g")]


def test_undefined_quality_storage(tmp_path):
    """Check that an undefined quality is stored and exported to HDF as NaN."""
    x = array([1.0])
    problem = create_problem_with_undefined_quality(x)
    file_path = tmp_path / "problem.h5"
    problem.to_hdf(file_path)
    for database in (
        problem.database,
        OptimizationProblem.from_hdf(file_path).database,
    ):
        for name in ("f_learning_quality", "g_learning_quality"):
            assert_equal(database[x][name], array([nan]))


@pytest.mark.parametrize("settings_class", [Surrogate_Settings, PCE_Settings])
def test_single_fold(settings_class, snapshot):
    """Check that the cross-validation requires at least two folds."""
    with assert_exception(ValidationError, snapshot):
        settings_class(quality_cv_n_folds=1)
