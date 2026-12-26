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

from typing import TYPE_CHECKING
from typing import Final

import pytest
from gemseo.discipline import AnalyticDiscipline
from gemseo.discipline import DisciplineChain
from gemseo.space import DesignSpace
from gemseo.space import RandomSpace
from gemseo.uncertainty.distribution import OTNormalDistribution_Settings
from gemseo.uncertainty.distribution import SPNormalDistribution_Settings

from gemseo_umdo.formulation.control_variate_settings import ControlVariate_Settings
from gemseo_umdo.formulation.pce_settings import PCE_Settings
from gemseo_umdo.formulation.sampling_settings import Sampling_Settings
from gemseo_umdo.formulation.sequential_sampling_settings import (
    SequentialSampling_Settings,
)
from gemseo_umdo.formulation.surrogate_settings import Surrogate_Settings
from gemseo_umdo.formulation.taylor_polynomial_settings import TaylorPolynomial_Settings

if TYPE_CHECKING:
    from collections.abc import Iterable

    from gemseo.util.typing import RealArray

    from gemseo_umdo.formulation.core.base import BaseUMDOFormulation
    from gemseo_umdo.formulation.core.base_settings import BaseUMDOFormulationSettings


@pytest.fixture
def disciplines() -> list[AnalyticDiscipline]:
    """The coupled disciplines."""
    disc0 = AnalyticDiscipline(
        {"f": "x0+y1+y2+u", "c": "x0+y1+y2+2*u", "o": "x0+y1+y2+3*u"}, name="D0"
    )
    disc1 = AnalyticDiscipline({"y1": "x0+x1+2*y2+u1"}, name="D1")
    disc2 = AnalyticDiscipline({"y2": "x0+x2+y1+u2"}, name="D2")
    return [disc0, disc1, disc2]


@pytest.fixture
def mdf_discipline() -> DisciplineChain:
    """A monodisciplinary version of `disciplines`."""
    disc0 = AnalyticDiscipline(
        {"f": "x0+y1+y2+u", "c": "x0+y1+y2+2*u", "o": "x0+y1+y2+3*u"}, name="D0"
    )
    disc1 = AnalyticDiscipline({"y1": "-(3*x0+x1+2*x2+u1+2*u2)"}, name="D1")
    disc2 = AnalyticDiscipline({"y2": "-(2*x0+x1+x2+u1+u2)"}, name="D2")
    return DisciplineChain([disc1, disc2, disc0])


@pytest.fixture
def design_space() -> DesignSpace:
    """The design space."""
    space = DesignSpace()
    space.add_variable("x0", lower_bound=0.0, upper_bound=1.0, value=0.5)
    space.add_variable("x1", lower_bound=0.0, upper_bound=2.0, value=0.5)
    space.add_variable("x2", lower_bound=0.0, upper_bound=3.0, value=0.5)
    return space


@pytest.fixture
def uncertain_space() -> RandomSpace:
    """The uncertain space."""
    space = RandomSpace()
    space.add_variable("u", SPNormalDistribution_Settings(mu=1.0, sigma=1.0))
    space.add_variable("u1", SPNormalDistribution_Settings(mu=2.0, sigma=2.0))
    space.add_variable("u2", SPNormalDistribution_Settings(mu=3.0, sigma=3.0))
    return space


@pytest.fixture
def quadratic_problem() -> tuple[AnalyticDiscipline, DesignSpace, RandomSpace]:
    """The discipline, design space and uncertain space of a quadratic problem."""
    discipline = AnalyticDiscipline(
        {"y": "(x+u)**2+(z+v)**3"}, name="quadratic_function"
    )

    design_space = DesignSpace()
    design_space.add_variable("x", lower_bound=-1, upper_bound=1.0, value=0.5)

    uncertain_space = RandomSpace()
    uncertain_space.add_variable("u", OTNormalDistribution_Settings())

    return discipline, design_space, uncertain_space


_settings: Final[tuple[BaseUMDOFormulationSettings, ...]] = (
    Sampling_Settings(n_samples=10),
    Sampling_Settings(n_samples=10, estimate_statistics_iteratively=False),
    SequentialSampling_Settings(n_samples=10),
    SequentialSampling_Settings(n_samples=10, estimate_statistics_iteratively=False),
    TaylorPolynomial_Settings(),
    TaylorPolynomial_Settings(second_order=True),
)
"""The settings of the U-MDO formulations compatible with the Dirac distribution."""


@pytest.fixture(params=_settings)
def statistic_estimation_settings_for_dirac(request):
    """Statistic estimation settings compatible with the Dirac distribution."""
    return request.param


all_settings: Final[tuple[BaseUMDOFormulationSettings, ...]] = (
    *_settings,
    ControlVariate_Settings(n_samples=10),
    PCE_Settings(n_samples=20),
    Surrogate_Settings(n_samples=20),
)
"""The settings of the U-MDO formulations, one or more per formulation."""


@pytest.fixture(params=all_settings)
def statistic_estimation_settings(request):
    """Statistic estimation settings."""
    return request.param


def make_g_fail(
    monkeypatch: pytest.MonkeyPatch,
    formulation: BaseUMDOFormulation,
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
