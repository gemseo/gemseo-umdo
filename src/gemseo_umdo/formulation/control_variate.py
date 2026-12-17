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
r"""Control variate-based U-MDO formulation.

[ControlVariate][gemseo_umdo.formulation.control_variate.ControlVariate] is a
[BaseUMDOFormulation][gemseo_umdo.formulation.core.base.BaseUMDOFormulation]
estimating the statistics with first-order Taylor polynomials as control variates:

$$\tilde{f}(x,u)=f(x,\mu) + (u-\mu)\frac{\partial f(x,\mu)}{\partial u}$$

where $u$ is a realization of the random variable $U$ and $\mu=\mathbb{E}[U]$.

The expectation $\mathbb{E}[f(x,U)]$ can be approximated
by the control variate estimator

$$\frac{1}{N}\sum_{i=1}^N f\left(x,U^{(i)}\right)
+\alpha_N\left(\frac{1}{N}\sum_{j=1}^N \tilde{f}\left(x,U^{(j)}\right)-f(x,\mu)\right)$$

where $\alpha_N$ is the empirical estimator
of $\frac{\text{cov}\left[f(x,U),\tilde{f}(x,u)\right]}
{\mathbb{V}\left[f(x,U)\right]}$
and $U^{(1)},\ldots,U^{(N)}$ are $N$ independent realizations of $U$.
"""

from __future__ import annotations

import logging
from functools import cached_property
from typing import TYPE_CHECKING
from typing import ClassVar

from gemseo.doe import MC_Settings
from gemseo.doe.factory import DOELibraryFactory
from gemseo.doe.scipy.scipy_doe import SciPyDOE
from gemseo.util.logging import LoggingContext
from gemseo.util.pydantic import create_model

from gemseo_umdo.formulation._function.control_variate import (
    StatisticFunctionForControlVariate,
)
from gemseo_umdo.formulation.control_variate_settings import ControlVariate_Settings
from gemseo_umdo.formulation.core.base import BaseUMDOFormulation
from gemseo_umdo.formulation.estimator.control_variate.factory import (
    ControlVariateEstimatorFactory,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gemseo.core.problem.evaluation import EvaluationProblem
    from gemseo.discipline import Discipline
    from gemseo.doe.core.base_doe_library import BaseDOELibrary
    from gemseo.formulation.core.base_settings import BaseFormulationSettings
    from gemseo.optimization import OptimizationProblem
    from gemseo.space import RandomSpace
    from gemseo.util.typing import RealArray


class ControlVariate(BaseUMDOFormulation):
    """Control variate-based U-MDO formulation.

    !!! note "DOE algorithms"
        This formulation uses a DOE algorithm;
        read the documentation of the [DOE algorithms][gemseo.doe]
        for more information about the available DOE algorithms and their settings.
    """

    settings_class: ClassVar[type[ControlVariate_Settings]] = ControlVariate_Settings

    _use_auxiliary_mdo_formulation: ClassVar[bool] = True

    __doe_algo: BaseDOELibrary
    """The DOE algorithm to sample the original functions of the uncertain problem."""

    __doe_algo_for_regressor: BaseDOELibrary
    """The DOE algorithm to sample the regressor."""

    _output_names_using_large_sample: set[str]
    """The names of the outputs whose statistics use the large sample."""

    _statistic_factory: ControlVariateEstimatorFactory = (
        ControlVariateEstimatorFactory()
    )

    _statistic_function_class: type[StatisticFunctionForControlVariate] = (
        StatisticFunctionForControlVariate
    )

    def __init__(  # noqa: D107
        self,
        problem: OptimizationProblem,
        disciplines: Sequence[Discipline],
        settings: ControlVariate_Settings | None = None,
        *,
        uncertain_space: RandomSpace,
        mdo_formulation_settings: BaseFormulationSettings | None = None,
    ) -> None:
        settings = create_model(self.settings_class, settings_model=settings)
        algo_name = settings.doe_algo_settings.target_class_name
        self.__doe_algo = DOELibraryFactory().create(algo_name)
        self.__doe_algo_for_regressor = DOELibraryFactory().create(
            settings.regressor_doe_algo_settings.target_class_name
        )
        self._output_names_using_large_sample = set()
        super().__init__(
            problem,
            disciplines,
            settings=settings,
            uncertain_space=uncertain_space,
            mdo_formulation_settings=mdo_formulation_settings,
        )

    def _register_statistic_function(  # noqa: D102
        self, function: StatisticFunctionForControlVariate
    ) -> None:
        output_names = self._output_names_using_large_sample
        output_name = function._output_name
        if function.uses_large_sample and output_name not in output_names:
            output_names.add(output_name)
            # The cached data have been computed
            # without the predictions at the large sample for this output.
            self.input_data_to_output_data.clear()

    @cached_property
    def _large_sample(self) -> RealArray:
        """The large sample of the uncertain variables to predict the control variates.

        It is drawn at first use
        from `regressor_n_samples` and `regressor_sampling_seed`
        and then reused at every design point,
        so that the statistics are reproducible.
        """
        settings = self._settings
        return SciPyDOE("MC").sample_space(
            self.uncertain_space,
            settings=MC_Settings(
                n_samples=settings.regressor_n_samples,
                seed=settings.regressor_sampling_seed,
            ),
        )

    @property
    def doe_algo(self) -> BaseDOELibrary:
        """The DOE library configured with an algorithm."""
        return self.__doe_algo

    def compute_samples(
        self, problem: EvaluationProblem, *, use_regressor_doe: bool = False
    ) -> None:
        """Evaluate the functions of a problem with a DOE algorithm.

        Args:
            problem: The problem.
            use_regressor_doe: Whether to use the DOE algorithm and settings
                for the regressor rather than those for the statistics.
        """
        if use_regressor_doe:
            doe_algo = self.__doe_algo_for_regressor
            settings_model = self._settings.regressor_doe_algo_settings
        else:
            doe_algo = self.__doe_algo
            settings_model = self._settings.doe_algo_settings

        # The statistics and the training dataset are computed from the database.
        settings_model = settings_model.model_copy(update={"use_database": True})
        with LoggingContext(logging.getLogger("gemseo")):
            doe_algo.execute(problem, settings=settings_model)
