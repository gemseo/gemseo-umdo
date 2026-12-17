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
from typing import TYPE_CHECKING
from typing import Any
from typing import Final

import pytest
from gemseo import from_pickle
from gemseo import to_pickle
from gemseo.discipline import AnalyticDiscipline
from gemseo.doe import CustomDOE_Settings
from gemseo.doe import MC_Settings
from gemseo.doe import OT_MONTE_CARLO_Settings
from gemseo.doe import OT_OPT_LHS_Settings
from gemseo.doe import PYDOE_FULLFACT_Settings
from gemseo.formulation import DisciplinaryOpt_Settings
from gemseo.formulation import MDF_Settings
from gemseo.machine_learning import RBFRegressor_Settings
from gemseo.optimization import OptimizationProblem
from gemseo.space import DesignSpace
from gemseo.space import RandomSpace
from gemseo.uncertainty.distribution import OTUniformDistribution_Settings
from gemseo.util.seeder import seed
from gemseo.util.testing.helper import assert_exception
from numpy import array
from numpy import diag
from numpy import diagonal
from numpy.testing import assert_allclose
from numpy.testing import assert_almost_equal
from numpy.testing import assert_equal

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


@pytest.mark.parametrize(
    "settings",
    [
        {
            "doe_algo_settings": MC_Settings(seed=1, n_samples=10),
            "regressor_doe_algo_settings": MC_Settings(seed=2, n_samples=10),
        },
        {
            "doe_algo_settings": MC_Settings(seed=1, n_samples=10),
            "regressor_doe_algo_settings": OT_OPT_LHS_Settings(seed=1, n_samples=10),
        },
        # The seed of the DOE settings is set to the default one of GEMSEO,
        # which differs from the default seed of the large sample.
        {"doe_algo_settings": MC_Settings(n_samples=10)},
        {
            "doe_algo_settings": PYDOE_FULLFACT_Settings(n_samples=10),
            "regressor_sampling_seed": seed,
        },
    ],
    ids=["different_seeds", "non_mc_training_doe", "default_seeds", "doe_without_seed"],
)
def test_seeds_validator(settings):
    """Check that the seeds validator accepts settings with no seed conflict."""
    ControlVariate_Settings(**settings)


@pytest.mark.parametrize(
    "settings",
    [
        {
            "doe_algo_settings": MC_Settings(seed=1, n_samples=10),
            "regressor_doe_algo_settings": MC_Settings(seed=1, n_samples=10),
        },
        {
            "doe_algo_settings": MC_Settings(seed=1, n_samples=10),
            "regressor_sampling_seed": 1,
        },
        {
            "doe_algo_settings": MC_Settings(n_samples=10),
            "regressor_sampling_seed": seed,
        },
        {
            "doe_algo_settings": OT_MONTE_CARLO_Settings(seed=1, n_samples=10),
            "regressor_sampling_seed": 1,
        },
    ],
    ids=[
        "training_dataset",
        "large_sample",
        "large_sample_with_default_seed",
        "large_sample_with_non_mc_doe",
    ],
)
def test_seeds_validator_error(settings, snapshot):
    """Check the error raised when two samplings use the same seed."""
    with assert_exception(ValueError, snapshot):
        ControlVariate_Settings(**settings)


def _create_formulation(
    regressor_settings: BaseRegressorSettings | None,
    samples: RealArray,
    add_statistics: bool = True,
    **settings: Any,
) -> ControlVariate:
    """Create a U-MDO formulation estimating statistics of a non-linear problem.

    Args:
        regressor_settings: The regressor settings if any.
        samples: The samples of the uncertain variable `u`.
        add_statistics: Whether to add the statistics.
        **settings: The other settings of the U-MDO formulation.

    Returns:
        The U-MDO formulation,
        whose objective is the mean of `f`
        and whose observables are the mean and the variance of `g`
        if `add_statistics`.
    """
    discipline = AnalyticDiscipline({"f": "x+u**2", "g": "x+u**3"})
    design_space = DesignSpace()
    design_space.add_variable("x", lower_bound=0.0, upper_bound=1.0, value=0.5)
    uncertain_space = RandomSpace()
    uncertain_space.add_variable("u", OTUniformDistribution_Settings())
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
    if add_statistics:
        formulation.problem.objective = formulation.create_objective("f", "Mean")
        formulation.add_observable("g", "Mean")
        formulation.add_observable("g", "Variance")

    return formulation


def _make_g_fail(
    monkeypatch: pytest.MonkeyPatch,
    formulation: ControlVariate,
    u_values: Iterable[float] | None = None,
    at_mean: bool = False,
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
    """
    if at_mean:
        problem = formulation.auxiliary_mdo_formulation.problem
    else:
        problem = formulation.mdo_formulation.problem

    (function,) = (function for function in problem.functions if function.name == "g")
    func = function.func

    def _fail(input_value: RealArray) -> RealArray:
        if u_values is None or input_value[0] in u_values:
            msg = "Failure of g."
            raise ValueError(msg)
        return func(input_value)

    monkeypatch.setattr(function, "func", _fail)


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


def test_failed_evaluation_warning(regressor_settings, monkeypatch, caplog):
    """Check the warning logged when an evaluation fails at a sample."""
    formulation = _create_formulation(regressor_settings, array([[0.1], [0.5], [0.9]]))
    _make_g_fail(monkeypatch, formulation, [0.5])
    caplog.set_level(logging.WARNING)
    formulation.problem.observables[0].evaluate(array([0.5]))
    assert [
        (level, text)
        for name, level, text in caplog.record_tuples
        if name == doe_sample_module.__name__
    ] == [
        (
            logging.WARNING,
            (
                "Some outputs or gradients are missing at some of the 3 samples "
                "of the uncertain variables, e.g. because their evaluation failed; "
                "the numbers of samples used to estimate the statistics are: 2 for g."
            ),
        )
    ]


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


def test_failed_evaluation_at_mean(monkeypatch):
    """Check the statistics of `f` when `g` fails at the mean of `u` with Taylor."""
    samples = array([[0.1], [0.9]])
    formulation = _create_formulation(None, samples)
    _make_g_fail(monkeypatch, formulation, [0.5], at_mean=True)
    reference = _create_formulation(None, samples)
    x = array([0.5])
    assert_allclose(
        formulation.problem.objective.evaluate(x),
        reference.problem.objective.evaluate(x),
        atol=1e-6,
    )


def test_failed_evaluation_at_mean_error(monkeypatch, snapshot):
    """Check the error raised when `g` fails at the mean of `u` with Taylor."""
    formulation = _create_formulation(None, array([[0.1], [0.9]]))
    _make_g_fail(monkeypatch, formulation, [0.5], at_mean=True)
    with assert_exception(ValueError, snapshot):
        formulation.problem.observables[0].evaluate(array([0.5]))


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


def _estimate_statistics_using_large_sample(formulation: ControlVariate) -> RealArray:
    """Estimate the probability and the variance of `g` at `x=0.5`.

    The probability always uses the large sample of the uncertain variables
    and the variance uses it with a regressor.

    Args:
        formulation: The U-MDO formulation.

    Returns:
        The probability and the variance of `g`.
    """
    formulation.add_observable("g", Probability_Settings(threshold=0.6))
    x = array([0.5])
    return array([
        observable.evaluate(x)[0] for observable in formulation.problem.observables[1:]
    ])


def test_large_sample_reproducibility(regressor_settings):
    """Check that two formulations estimate the same statistics at the same point.

    The DOE algorithms do not use OpenTURNS,
    whose seeding of its global random generator would hide the issue.
    """
    statistics, other_statistics = (
        _estimate_statistics_using_large_sample(
            _create_formulation(
                regressor_settings,
                array([[0.1], [0.5], [0.9]]),
                regressor_doe_algo_settings=MC_Settings(n_samples=10, seed=4),
            )
        )
        for _ in range(2)
    )
    assert_equal(statistics, other_statistics)


def test_large_sample_seed(regressor_settings):
    """Check that the large sample depends on regressor_sampling_seed."""
    samples = array([[0.1], [0.5], [0.9]])
    statistics = _estimate_statistics_using_large_sample(
        _create_formulation(regressor_settings, samples)
    )
    other_statistics = _estimate_statistics_using_large_sample(
        _create_formulation(regressor_settings, samples, regressor_sampling_seed=3)
    )
    assert statistics[1] != other_statistics[1]


def test_large_sample_size():
    """Check that the size of the large sample is regressor_n_samples."""
    formulation = _create_formulation(
        None, array([[0.1], [0.9]]), regressor_n_samples=12
    )
    assert formulation._large_sample.shape == (12, 1)


@pytest.mark.parametrize(
    ("statistic_settings", "uses_large_sample"),
    [
        (Mean_Settings(), {"taylor": False, "regressor": False}),
        (Variance_Settings(), {"taylor": False, "regressor": True}),
        (StandardDeviation_Settings(), {"taylor": False, "regressor": True}),
        (Margin_Settings(), {"taylor": False, "regressor": True}),
        (Probability_Settings(threshold=0.6), {"taylor": True, "regressor": True}),
    ],
    ids=["mean", "variance", "standard_deviation", "margin", "probability"],
)
def test_large_sample_use(regressor_settings, statistic_settings, uses_large_sample):
    """Check that the large sample is drawn only for the statistics using it.

    With a regressor,
    the variance of the control variate is estimated from the large sample.
    """
    formulation = _create_formulation(
        regressor_settings, array([[0.1], [0.5], [0.9]]), add_statistics=False
    )
    formulation.add_observable("f", statistic_settings)
    formulation.problem.observables[0].evaluate(array([0.5]))
    control_variate = "taylor" if regressor_settings is None else "regressor"
    assert ("_large_sample" in formulation.__dict__) is uses_large_sample[
        control_variate
    ]


def test_large_sample_after_evaluation(regressor_settings):
    """Check a statistic using the large sample added after an evaluation.

    The data cached at the design point were computed
    without the predictions at the large sample.
    """
    samples = array([[0.1], [0.5], [0.9]])
    formulation = _create_formulation(regressor_settings, samples)
    x = array([0.5])
    formulation.problem.objective.evaluate(x)
    formulation.add_observable("f", Probability_Settings(threshold=0.6))
    reference = _create_formulation(regressor_settings, samples)
    reference.add_observable("f", Probability_Settings(threshold=0.6))
    assert_equal(
        formulation.problem.observables[-1].evaluate(x),
        reference.problem.observables[-1].evaluate(x),
    )
