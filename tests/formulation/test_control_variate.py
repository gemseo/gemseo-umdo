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
"""Test for the UMDO formulation ControlVariate."""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING
from typing import Final

import pytest
from gemseo import from_pickle
from gemseo import to_pickle
from gemseo.discipline import AnalyticDiscipline
from gemseo.doe import CustomDOE_Settings
from gemseo.doe import MC_Settings
from gemseo.doe import OT_OPT_LHS_Settings
from gemseo.formulation import DisciplinaryOpt_Settings
from gemseo.formulation import MDF_Settings
from gemseo.machine_learning import FCERegressor_Settings
from gemseo.machine_learning import RBFRegressor_Settings
from gemseo.optimization import OptimizationProblem
from gemseo.space import DesignSpace
from gemseo.space import RandomSpace
from gemseo.uncertainty.distribution import OTUniformDistribution_Settings
from gemseo.util.testing.helper import assert_exception
from numpy import array
from numpy import diag
from numpy import diagonal
from numpy.testing import assert_allclose
from numpy.testing import assert_almost_equal
from numpy.testing import assert_array_equal
from numpy.testing import assert_equal
from openturns import RandomGenerator

from gemseo_umdo.formulation._function import doe_sample as doe_sample_module
from gemseo_umdo.formulation.control_variate import ControlVariate
from gemseo_umdo.formulation.control_variate_settings import ControlVariate_Settings
from gemseo_umdo.formulation.estimator.control_variate.margin import Margin
from gemseo_umdo.formulation.estimator.control_variate.mean import Mean
from gemseo_umdo.formulation.estimator.control_variate.probability import Probability
from gemseo_umdo.formulation.estimator.control_variate.standard_deviation import (
    StandardDeviation,
)
from gemseo_umdo.formulation.estimator.control_variate.variance import Variance
from gemseo_umdo.scenario.mdo import UMDOScenario
from gemseo_umdo.statistic.settings.margin import Margin_Settings
from gemseo_umdo.statistic.settings.mean import Mean_Settings
from gemseo_umdo.statistic.settings.probability import Probability_Settings
from gemseo_umdo.statistic.settings.standard_deviation import StandardDeviation_Settings
from gemseo_umdo.statistic.settings.variance import Variance_Settings

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Sequence

    from gemseo.discipline import Discipline
    from gemseo.machine_learning.regression.core.base_regressor_settings import (
        BaseRegressorSettings,
    )
    from gemseo.util.typing import RealArray


@pytest.fixture(params=[None, RBFRegressor_Settings()], ids=["taylor", "regressor"])
def regressor_settings(request) -> BaseRegressorSettings | None:
    """The regressor settings if any."""
    return request.param


@pytest.fixture
def umdo_formulation(
    disciplines: Sequence[Discipline],
    design_space: DesignSpace,
    uncertain_space: RandomSpace,
    regressor_settings: BaseRegressorSettings,
) -> ControlVariate:
    """The UMDO formulation."""
    formulation = ControlVariate(
        OptimizationProblem(design_space),
        disciplines,
        ControlVariate_Settings(
            doe_algo_settings=CustomDOE_Settings(samples=array([[0.0] * 3, [1.0] * 3])),
            regressor_settings=regressor_settings,
        ),
        uncertain_space=uncertain_space,
    )
    formulation.problem.objective = formulation.create_objective("f", "Mean")
    formulation.add_constraint("c", "Mean")
    formulation.add_observable("o", "Mean")
    return formulation


@pytest.fixture(scope="module")
def algo_data() -> CustomDOE_Settings:
    """The settings of the DOE algorithm."""
    return CustomDOE_Settings(samples=array([[0.0] * 3]))


@pytest.fixture
def scenario(disciplines, design_space, uncertain_space, algo_data) -> UMDOScenario:
    """A DOE-based u-scenario."""
    scn = UMDOScenario(
        disciplines,
        design_space,
        uncertain_space,
        statistic_estimation_settings=ControlVariate_Settings(
            doe_algo_settings=CustomDOE_Settings(samples=array([[0.0] * 3, [1.0] * 3])),
        ),
        formulation_settings=MDF_Settings(),
    )
    scn.add_objective("f", "Mean")
    scn.add_constraint("c", Margin_Settings(factor=3.0))
    scn.add_observable("o", "Variance")
    scn.execute(algo_data)
    return scn


def test_scenario_optimum(scenario):
    """Check the optimum returned by the UMDOScenario."""
    assert_equal(scenario.optimization_result.x_opt, array([0.0] * 3))
    assert_allclose(scenario.optimization_result.f_opt, array([-12.0]), atol=1e-6)


def test_scenario_serialization(scenario, tmp_path, algo_data):
    """Check the serialization of a UMDOScenario."""
    file_path = tmp_path / "scenario.h5"
    to_pickle(scenario, file_path)
    saved_scn = from_pickle(file_path)
    saved_scn.execute(algo_data)
    assert_equal(scenario.optimization_result.x_opt, array([0.0] * 3))
    assert_allclose(scenario.optimization_result.f_opt, array([-12.0]), atol=1e-6)
    assert_equal(saved_scn.optimization_result.x_opt, array([0.0] * 3))
    assert_allclose(saved_scn.optimization_result.f_opt, array([-12.0]), atol=1e-6)


def test_mdo_formulation_objective(umdo_formulation, mdf_discipline):
    """Check that the MDO formulation can compute the objective correctly."""
    objective = umdo_formulation.mdo_formulation.problem.observables[0]
    input_data = {name: array([2.0]) for name in ["u", "u1", "u2"]}
    assert_equal(
        objective.evaluate(array([2.0] * 3)), mdf_discipline.execute(input_data)["f"]
    )


def test_mdo_formulation_constraint(umdo_formulation, mdf_discipline):
    """Check that the MDO formulation can compute the constraints correctly."""
    constraint = umdo_formulation.mdo_formulation.problem.observables[1]
    input_data = {name: array([2.0]) for name in ["u", "u1", "u2"]}
    assert_equal(
        constraint.evaluate(array([2.0] * 3)), mdf_discipline.execute(input_data)["c"]
    )


def test_mdo_formulation_observable(umdo_formulation, mdf_discipline):
    """Check that the MDO formulation can compute the observables correctly."""
    observable = umdo_formulation.mdo_formulation.problem.observables[2]
    input_data = {name: array([2.0]) for name in ["u", "u1", "u2"]}
    assert_equal(
        observable.evaluate(array([2.0] * 3)), mdf_discipline.execute(input_data)["o"]
    )


def test_umdo_formulation_objective(umdo_formulation):
    """Check that the UMDO formulation can compute the objective correctly."""
    objective = umdo_formulation.problem.objective
    expected = -12.0 if umdo_formulation._settings.regressor_settings is None else -2.0
    assert_allclose(objective.evaluate(array([0.0] * 3)), array([expected]), atol=1e-6)


def test_umdo_formulation_constraint(umdo_formulation):
    """Check that the UMDO formulation can compute the constraints correctly."""
    constraint = umdo_formulation.problem.constraints[0]
    expected = -11.0 if umdo_formulation._settings.regressor_settings is None else -1.5
    assert_allclose(constraint.evaluate(array([0.0] * 3)), array([expected]), atol=1e-6)


def test_umdo_formulation_observable(umdo_formulation):
    """Check that the UMDO formulation can compute the observables correctly."""
    observable = umdo_formulation.problem.observables[0]
    expected = -10.0 if umdo_formulation._settings.regressor_settings is None else -1.0
    assert_allclose(observable.evaluate(array([0.0] * 3)), array([expected]))


def test_clear_inner_database(umdo_formulation):
    """Check that the inner database is cleared before sampling."""
    obj_value = umdo_formulation.problem.objective.evaluate(array([0.0] * 3))
    # The inner problem depending on the uncertain variables is reset
    # when the outer problem changes the values of the design variables
    # to avoid recovering the data stored in the inner database
    # and force new evaluations of the functions attached to the inner problem.
    assert (
        umdo_formulation.problem.objective.evaluate(array([1.0, 0.0, 0.0])) != obj_value
    )


mean: Final[RealArray] = array([1.0, 2.0])
"""The mean of the regressor's output vector."""

jac: Final[RealArray] = array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
"""The Jacobian of the regressor's output vector used to compute the variance."""

variance: Final[RealArray] = diagonal(jac @ diag(array([1.0, 2.0, 1.5])) @ jac.T)
"""The variance of the regressor's output vector."""


def test_estimate_mean():
    """Check the estimation of the mean."""
    statistic_function = Mean(Mean_Settings())
    assert_almost_equal(
        statistic_function.estimate_statistic(
            array([[0.0, 0.0], [1.0, 2.0]]),
            mean,
            variance,
            array([[1.0, 1.1], [2.0, 2.1]]),
            array([[1.3, 1.4], [2.6, 2.7]]),
        ),
        array([0.0, 1.8]),
    )


def test_estimate_variance():
    """Check the estimation of the variance."""
    statistic_function = Variance(Variance_Settings())
    assert_almost_equal(
        statistic_function.estimate_statistic(
            array([[0.0, 0.0], [1.0, 2.0]]),
            mean,
            variance,
            array([[1.0, 1.1], [2.0, 2.1]]),
            array([[1.3, 1.4], [2.6, 2.7]]),
        ),
        array([0.25, 1.0]),
        decimal=6,
    )


def test_estimate_standard_derivation():
    """Check the estimation of the standard deviation."""
    statistic_function = StandardDeviation(StandardDeviation_Settings())
    assert_almost_equal(
        statistic_function.estimate_statistic(
            array([[0.0, 0.0], [1.0, 2.0]]),
            mean,
            variance,
            array([[1.0, 1.1], [2.0, 2.1]]),
            array([[1.3, 1.4], [2.6, 2.7]]),
        ),
        array([0.25, 1.0]) ** 0.5,
        decimal=6,
    )


def test_estimate_margin():
    """Check the estimation of the margin."""
    statistic_function = Margin(Margin_Settings(factor=3))
    assert_almost_equal(
        statistic_function.estimate_statistic(
            array([[0.0, 0.0], [1.0, 2.0]]),
            mean,
            variance,
            array([[1.0, 1.1], [2.0, 2.1]]),
            array([[1.3, 1.4], [2.6, 2.7]]),
        ),
        array([0.0, 1.8]) + 3 * array([0.25, 1.0]) ** 0.5,
        decimal=6,
    )


@pytest.mark.parametrize(
    ("estimator", "expected"),
    [
        (Mean(Mean_Settings()), 1),
        (Variance(Variance_Settings()), 2),
        (StandardDeviation(StandardDeviation_Settings()), 2),
        (Margin(Margin_Settings()), 2),
        (Probability(Probability_Settings(threshold=0.0)), 1),
    ],
    ids=["mean", "variance", "standard_deviation", "margin", "probability"],
)
def test_min_n_samples(estimator, expected):
    """Check the minimum number of samples to estimate a statistic."""
    assert estimator.min_n_samples == expected


@pytest.mark.parametrize(
    ("greater", "result"), [(False, array([1.0, 0.5])), (True, array([0.0, 0.5]))]
)
def test_estimate_probability(greater, result):
    """Check the estimation of the probability."""
    statistic_function = Probability(
        Probability_Settings(threshold=1.5, greater=greater),
    )
    assert_equal(
        statistic_function.estimate_statistic(
            array([[0.0, 0.0], [1.0, 2.0]]),
            mean,
            variance,
            array([[1.0], [2.0]]),
            array([[1.3], [2.6]]),
        ),
        result,
    )


def test_uncertain_input_data_non_normalization():
    """Check that the uncertain input data non-normalization is managed correcty."""
    discipline = AnalyticDiscipline({"f": "x+u"})
    design_space = DesignSpace()
    design_space.add_variable("x")
    uncertain_space = RandomSpace()
    uncertain_space.add_variable(
        "u", OTUniformDistribution_Settings(minimum=0.0, maximum=1.5)
    )
    scenario = UMDOScenario(
        [discipline],
        design_space,
        uncertain_space,
        statistic_estimation_settings=ControlVariate_Settings(n_samples=2),
        formulation_settings=DisciplinaryOpt_Settings(),
    )
    scenario.add_objective("f", "Mean")
    scenario.execute(CustomDOE_Settings(samples=array([[1.0]])))
    assert_almost_equal(discipline.io.get("x"), array([1.0]))
    # u = 1.125, f = 2.125 and dfdu = 1. before bug fix
    assert_almost_equal(discipline.io.get("u"), array([0.75]))
    assert_almost_equal(discipline.io.get("f"), array([1.75]))


def test_seeds_validator():
    """Verify that the seeds validator of ControlVariate_Settings works correctly."""
    ControlVariate_Settings(
        doe_algo_settings=MC_Settings(seed=1, n_samples=10),
        regressor_doe_algo_settings=MC_Settings(seed=2, n_samples=10),
    )
    ControlVariate_Settings(
        doe_algo_settings=MC_Settings(seed=1, n_samples=10),
        regressor_doe_algo_settings=OT_OPT_LHS_Settings(seed=1, n_samples=10),
    )

    with pytest.raises(
        ValueError,
        match=re.escape(
            "The seed for sampling "
            "and the seed for creating the training dataset must be different; "
            "both are 1."
        ),
    ):
        ControlVariate_Settings(
            doe_algo_settings=MC_Settings(seed=1, n_samples=10),
            regressor_doe_algo_settings=MC_Settings(seed=1, n_samples=10),
        )


def _create_formulation(
    regressor_settings: BaseRegressorSettings | None,
    samples: RealArray,
    regressor_samples: RealArray | None = None,
    eval_jac: bool = False,
) -> ControlVariate:
    """Create a U-MDO formulation estimating statistics of a non-linear problem.

    Args:
        regressor_settings: The regressor settings if any.
        samples: The samples of the uncertain variable `u`.
        regressor_samples: The samples of the uncertain variable `u`
            to train the regressor.
            If `None`, use the default DOE algorithm.
        eval_jac: Whether to evaluate the gradients
            at the samples to train the regressor.
            This argument is ignored when `regressor_samples` is `None`.

    Returns:
        The U-MDO formulation,
        whose objective is the mean of `f`
        and whose observables are the mean and the variance of `g`.
    """
    discipline = AnalyticDiscipline({"f": "x+u**2", "g": "x+u**3"})
    design_space = DesignSpace()
    design_space.add_variable("x", lower_bound=0.0, upper_bound=1.0, value=0.5)
    uncertain_space = RandomSpace()
    uncertain_space.add_variable("u", OTUniformDistribution_Settings())
    settings = {}
    if regressor_samples is not None:
        settings["regressor_doe_algo_settings"] = CustomDOE_Settings(
            samples=regressor_samples, eval_jac=eval_jac
        )

    formulation = ControlVariate(
        OptimizationProblem(design_space),
        [discipline],
        ControlVariate_Settings(
            doe_algo_settings=CustomDOE_Settings(samples=samples),
            regressor_settings=regressor_settings,
            **settings,
        ),
        uncertain_space=uncertain_space,
        mdo_formulation_settings=DisciplinaryOpt_Settings(),
    )
    formulation.problem.objective = formulation.create_objective("f", "Mean")
    formulation.add_observable("g", "Mean")
    formulation.add_observable("g", "Variance")
    return formulation


def _make_g_fail(
    monkeypatch: pytest.MonkeyPatch,
    formulation: ControlVariate,
    u_values: Iterable[float] | None = None,
    at_mean: bool = False,
    gradient: bool = False,
) -> None:
    """Make the evaluation of `g` fail.

    Args:
        monkeypatch: The pytest fixture to patch the function.
        formulation: The U-MDO formulation.
        u_values: The values of `u` at which the evaluation fails.
            If `None`, it fails at all the samples.
        at_mean: Whether to make fail the function evaluated
            at the mean of the uncertain variables by the Taylor polynomial
            rather than the one evaluated at the samples.
        gradient: Whether to make fail the evaluation of the gradient of `g`
            rather than the one of `g`.
    """
    if at_mean:
        problem = formulation.auxiliary_mdo_formulation.problem
    else:
        problem = formulation.mdo_formulation.problem

    (function,) = (function for function in problem.functions if function.name == "g")
    attribute_name = "jac" if gradient else "func"
    func = getattr(function, attribute_name)

    def _fail(input_value: RealArray) -> RealArray:
        if u_values is None or input_value[0] in u_values:
            msg = "Failure of g."
            raise ValueError(msg)
        return func(input_value)

    monkeypatch.setattr(function, attribute_name, _fail)


def test_failed_evaluation(regressor_settings, monkeypatch):
    """Check the statistics when an evaluation fails at a sample.

    The evaluation of `g` fails at the second sample,
    while `f`, evaluated before `g`, is available at all the samples.
    The statistics of `g` are then estimated
    as if the DOE algorithm had not generated this sample,
    while those of `f` use all the samples.
    """
    samples = array([[0.1], [0.5], [0.9]])
    formulation = _create_formulation(regressor_settings, samples)
    _make_g_fail(monkeypatch, formulation, [0.5])
    reference = _create_formulation(regressor_settings, samples)
    reference_without_failed_sample = _create_formulation(
        regressor_settings, samples[[0, 2]]
    )
    x = array([0.5])
    assert_allclose(
        formulation.problem.objective.evaluate(x),
        reference.problem.objective.evaluate(x),
        atol=1e-6,
    )
    for observable, expected_observable in zip(
        formulation.problem.observables,
        reference_without_failed_sample.problem.observables,
        strict=True,
    ):
        assert_allclose(
            observable.evaluate(x), expected_observable.evaluate(x), atol=1e-6
        )


_regressor_samples: Final[RealArray] = array([[0.2], [0.4], [0.6], [0.8]])
"""The samples of the uncertain variable `u` to train the regressor."""


@pytest.fixture
def openturns_random_generator() -> Iterator[None]:
    """Restore the state of the random generator of OpenTURNS after the test."""
    state = RandomGenerator.GetState()
    yield
    RandomGenerator.SetState(state)


@pytest.mark.parametrize(
    ("regressor_settings", "gradient"),
    [
        (RBFRegressor_Settings(), False),
        (FCERegressor_Settings(learn_jacobian_data=True), True),
    ],
    ids=["output", "gradient"],
)
@pytest.mark.usefixtures("openturns_random_generator")
def test_failed_evaluation_for_regressor(regressor_settings, gradient, monkeypatch):
    """Check the statistics when an evaluation fails at a sample to train the regressor.

    The evaluation of `g`, or of its gradient when the regressor learns from them,
    fails at the second sample to train the regressor,
    while `f`, evaluated before `g`, is available at this sample.
    As the regressor learns all the outputs from the same samples,
    it is trained as if the DOE algorithm had not generated this sample.
    """
    samples = array([[0.1], [0.5], [0.9]])
    formulation = _create_formulation(
        regressor_settings, samples, _regressor_samples, eval_jac=gradient
    )
    _make_g_fail(monkeypatch, formulation, [0.4], gradient=gradient)
    reference = _create_formulation(
        regressor_settings, samples, _regressor_samples[[0, 2, 3]], eval_jac=gradient
    )
    x = array([0.5])
    values = []
    for problem in [formulation.problem, reference.problem]:
        # The statistics are estimated from random samples of the regressor,
        # whose generator is reset to compare these estimations.
        RandomGenerator.SetSeed(1)
        values.append([
            function.evaluate(x)
            for function in [problem.objective, *problem.observables]
        ])

    assert_allclose(*values, atol=1e-6)


@pytest.mark.parametrize(
    (
        "regressor_settings",
        "regressor_samples",
        "u_values",
        "gradient",
        "expected_message",
    ),
    [
        (
            None,
            None,
            [0.5],
            False,
            (
                "Some outputs or gradients are missing at some of the 3 samples "
                "of the uncertain variables, e.g. because their evaluation failed; "
                "the numbers of samples used to estimate the statistics are: 2 for g."
            ),
        ),
        (
            RBFRegressor_Settings(),
            None,
            [0.5],
            False,
            (
                "Some outputs or gradients are missing at some of the 3 samples "
                "of the uncertain variables, e.g. because their evaluation failed; "
                "the numbers of samples used to estimate the statistics are: 2 for g."
            ),
        ),
        (
            RBFRegressor_Settings(),
            _regressor_samples,
            [0.4],
            False,
            (
                "Some outputs or gradients are missing at some of the 4 distinct "
                "samples of the uncertain variables, "
                "e.g. because their evaluation failed; "
                "the regressor is trained from the 3 samples where all are available, "
                "as the numbers of samples where they are missing are: 1 for g."
            ),
        ),
        (
            FCERegressor_Settings(learn_jacobian_data=True),
            _regressor_samples,
            [0.4],
            True,
            (
                "Some outputs or gradients are missing at some of the 4 distinct "
                "samples of the uncertain variables, "
                "e.g. because their evaluation failed; "
                "the regressor is trained from the 3 samples where all are available, "
                "as the numbers of samples where they are missing are: 1 for @g."
            ),
        ),
    ],
    ids=[
        "taylor-statistics",
        "regressor-statistics",
        "regressor-regressor_training",
        "regressor-regressor_training-gradient",
    ],
)
def test_failed_evaluation_warning(
    regressor_settings,
    regressor_samples,
    u_values,
    gradient,
    expected_message,
    monkeypatch,
    caplog,
):
    """Check the warning logged when an evaluation fails at a sample.

    The sample is one used to estimate the statistics
    or one used to train the regressor,
    in which case the evaluation of a gradient the regressor learns from can fail.
    """
    formulation = _create_formulation(
        regressor_settings,
        array([[0.1], [0.5], [0.9]]),
        regressor_samples,
        eval_jac=gradient,
    )
    _make_g_fail(monkeypatch, formulation, u_values, gradient=gradient)
    caplog.set_level(logging.WARNING)
    formulation.problem.observables[0].evaluate(array([0.5]))
    assert [
        (level, text)
        for name, level, text in caplog.record_tuples
        if name == doe_sample_module.__name__
    ] == [(logging.WARNING, expected_message)]


@pytest.mark.parametrize(
    ("samples", "u_values", "observable_index"),
    [
        (array([[0.1], [0.9]]), None, 0),
        (array([[0.1], [0.5], [0.9]]), [0.1, 0.9], 1),
    ],
    ids=["mean_at_all_samples", "variance_at_all_samples_but_one"],
)
def test_failed_evaluation_error(
    regressor_settings, monkeypatch, snapshot, samples, u_values, observable_index
):
    """Check the error raised when an evaluation fails at too many samples."""
    formulation = _create_formulation(regressor_settings, samples)
    _make_g_fail(monkeypatch, formulation, u_values)
    x = array([0.5])
    with assert_exception(ValueError, snapshot):
        formulation.problem.observables[observable_index].evaluate(x)


_regressor_samples_without_g: Final[tuple[float, ...]] = (0.2, 0.4, 0.6, 0.8)
"""The values of `u` at which `g` fails, i.e. all the samples to train the regressor."""


@pytest.mark.parametrize(
    ("regressor_settings", "samples", "regressor_samples", "u_values", "at_mean"),
    [
        (None, array([[0.1], [0.9]]), None, [0.5], True),
        (
            RBFRegressor_Settings(),
            array([[0.1], [0.9]]),
            _regressor_samples,
            None,
            False,
        ),
        (
            RBFRegressor_Settings(),
            array([[0.1], [0.9]]),
            _regressor_samples,
            _regressor_samples_without_g,
            False,
        ),
    ],
    ids=[
        "taylor-at_mean",
        "regressor-at_all_samples",
        "regressor-at_all_samples_to_train_the_regressor",
    ],
)
@pytest.mark.usefixtures("openturns_random_generator")
def test_failed_evaluation_of_other_output(
    regressor_settings, samples, regressor_samples, u_values, at_mean, monkeypatch
):
    """Check the statistics of `f` when `g` fails at the mean or at all the samples.

    A failure of `g` stops the estimation of its own statistics only.
    """
    formulation = _create_formulation(regressor_settings, samples, regressor_samples)
    _make_g_fail(monkeypatch, formulation, u_values, at_mean=at_mean)
    reference = _create_formulation(regressor_settings, samples, regressor_samples)
    x = array([0.5])
    values = []
    for problem in [formulation.problem, reference.problem]:
        # The statistics can be estimated from random samples of the regressor,
        # whose generator is reset to compare these estimations.
        RandomGenerator.SetSeed(1)
        values.append(problem.objective.evaluate(x))

    assert_allclose(*values, atol=1e-6)


@pytest.mark.parametrize(
    ("regressor_settings", "regressor_samples", "u_values", "at_mean"),
    [
        (None, None, [0.5], True),
        (
            RBFRegressor_Settings(),
            _regressor_samples,
            _regressor_samples_without_g,
            False,
        ),
    ],
    ids=["taylor-at_mean", "regressor-at_all_samples_to_train_the_regressor"],
)
def test_failed_evaluation_of_other_output_error(
    regressor_settings, regressor_samples, u_values, at_mean, monkeypatch, snapshot
):
    """Check the error raised when `g` fails at the mean or to train the regressor."""
    formulation = _create_formulation(
        regressor_settings, array([[0.1], [0.9]]), regressor_samples
    )
    _make_g_fail(monkeypatch, formulation, u_values, at_mean=at_mean)
    with assert_exception(ValueError, snapshot):
        formulation.problem.observables[0].evaluate(array([0.5]))


@pytest.mark.parametrize(
    ("use_regressor_doe", "expected"),
    [(False, array([[0.1], [0.5], [0.9]])), (True, _regressor_samples)],
    ids=["statistics", "regressor"],
)
def test_compute_samples(use_regressor_doe, expected):
    """Check that compute_samples returns the samples generated by the DOE algorithm.

    The DOE algorithm is the one for the statistics or the one for the regressor.
    """
    formulation = _create_formulation(
        RBFRegressor_Settings(), array([[0.1], [0.5], [0.9]]), _regressor_samples
    )
    samples = formulation.compute_samples(
        formulation.mdo_formulation.problem, use_regressor_doe=use_regressor_doe
    )
    assert_array_equal(samples, expected)


def test_without_database(regressor_settings):
    """Check that the statistics do not depend on the setting use_database."""
    samples = array([[0.1], [0.5], [0.9]])
    formulation = _create_formulation(regressor_settings, samples)
    formulation._settings.doe_algo_settings = CustomDOE_Settings(
        samples=samples, use_database=False
    )
    reference = _create_formulation(regressor_settings, samples)
    x = array([0.5])
    assert_allclose(
        formulation.problem.objective.evaluate(x),
        reference.problem.objective.evaluate(x),
        atol=1e-6,
    )
