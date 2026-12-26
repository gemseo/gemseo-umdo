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
r"""Surrogate-based U-MDO formulation.

[Surrogate][gemseo_umdo.formulation.surrogate.Surrogate] is a
[BaseUMDOFormulation][gemseo_umdo.formulation.core.base.BaseUMDOFormulation]
estimating the statistics with (quasi) Monte Carlo techniques
applied to a surrogate model.

E.g.

$$\mathbb{E}[f(x,U)] \approx \frac{1}{N}\sum_{i=1}^N \hat{f}_x\left(U^{(i)}\right)$$

or

$$\mathbb{V}[f(x,U)] \approx
\frac{1}{N}\sum_{i=1}^N \left(\hat{f}_x\left(U^{(i)}\right)-
\frac{1}{N}\sum_{j=1}^N \hat{f}_x\left(U^{(j)}\right)\right)^2$$

where $\hat{f}_x$ is a surrogate model of $f$ at $x$,
$U$ is normally distributed
with mean $\mu$ and variance $\sigma^2$
and $U^{(1)},\ldots,U^{(N)}$ are $N$ realizations of $U$
obtained with an optimized Latin hypercube sampling technique.
"""

from __future__ import annotations

import logging
from numbers import Number
from operator import gt
from operator import lt
from typing import TYPE_CHECKING
from typing import ClassVar

from gemseo.doe import MC_Settings
from gemseo.doe.factory import DOELibraryFactory
from gemseo.doe.scipy.scipy_doe import SciPyDOE
from gemseo.machine_learning.regression.quality.factory import RegressorQualityFactory
from gemseo.util.hashable_ndarray import HashableNdarray
from gemseo.util.logging import LoggingContext
from gemseo.util.pydantic import create_model
from numpy import full

from gemseo_umdo.formulation._function.surrogate import StatisticFunctionForSurrogate
from gemseo_umdo.formulation._function.surrogate import _qualities_name
from gemseo_umdo.formulation.core.base import BaseUMDOFormulation
from gemseo_umdo.formulation.estimator.sampling.factory import SamplingEstimatorFactory
from gemseo_umdo.formulation.surrogate_settings import Surrogate_Settings

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Mapping
    from collections.abc import Sequence

    from gemseo.core.problem.evaluation import EvaluationProblem
    from gemseo.dataset import IODataset
    from gemseo.discipline import Discipline
    from gemseo.doe.core.base_doe_library import BaseDOELibrary
    from gemseo.formulation.core.base_settings import BaseFormulationSettings
    from gemseo.machine_learning.regression.core.base_regressor_quality import (
        BaseRegressorQuality,
    )
    from gemseo.optimization import OptimizationProblem
    from gemseo.space import RandomSpace
    from gemseo.util.typing import RealArray


class Surrogate(BaseUMDOFormulation):
    """Surrogate-based U-MDO formulation.

    !!! note "DOE algorithms"
        This formulation uses a DOE algorithm;
        read the documentation of the [DOE algorithms][gemseo.doe]
        for more information about the available DOE algorithms and their settings.

    !!! note "Regression algorithms"
        This formulation uses a regression algorithm;
        read the documentation of the
        [regression models][gemseo.machine_learning.regression.model]
        for more information about the available regression models and their settings.
    """

    settings_class: ClassVar[type[Surrogate_Settings]] = Surrogate_Settings

    __doe_algo: BaseDOELibrary
    """The DOE library to execute the DOE algorithm."""

    cv_threshold: dict[str, RealArray]
    """The cross-validation threshold component-wise."""

    input_samples: dict[str, RealArray]
    """The input_samples."""

    is_surrogate_quality_bad: Callable[[float, float], bool]
    """A function to indicate if the regressor is good for an output component."""

    quality: type[BaseRegressorQuality]
    """The class to assess the quality of the regressor."""

    quality_threshold: float | Mapping[str, float | Iterable[float]]
    """The learning quality threshold below which a warning is logged."""

    quality_cv_options: dict[str, bool | int | None]
    """The options of the CV technique; if empty, do not use it."""

    quality_cv_threshold: float | Mapping[str, float | Iterable[float]]
    """The CV quality threshold below which a warning is logged."""

    quality_operators: tuple[str, str]
    """The operators ``(o1, o2)`` to compare the quality of the regressor and a
    threshold.

    "A o1 B" means that A is better or equal to B. "A o2 B" means that A is less good
    than B.
    """

    threshold: dict[str, RealArray]
    """The learning quality threshold component-wise."""

    _statistic_factory: SamplingEstimatorFactory = SamplingEstimatorFactory()

    _statistic_function_class: type[StatisticFunctionForSurrogate] = (
        StatisticFunctionForSurrogate
    )

    def __init__(  # noqa: D107
        self,
        problem: OptimizationProblem,
        disciplines: Sequence[Discipline],
        settings: Surrogate_Settings | None = None,
        *,
        uncertain_space: RandomSpace,
        mdo_formulation_settings: BaseFormulationSettings | None = None,
    ) -> None:
        settings = create_model(self.settings_class, settings_model=settings)
        algo_name = settings.doe_algo_settings.target_class_name
        self.__doe_algo = DOELibraryFactory().create(algo_name)
        self._estimators = []
        self.input_samples = uncertain_space.convert_array_to_dict(
            SciPyDOE("MC").sample_space(
                uncertain_space,
                settings=MC_Settings(
                    n_samples=settings.regressor_n_samples,
                    seed=settings.regressor_sampling_seed,
                ),
            )
        )
        self.quality = RegressorQualityFactory().get_class(settings.quality_name)
        if settings.quality_cv_compute:
            self.quality_cv_options = {
                "n_folds": settings.quality_cv_n_folds,
                "seed": settings.quality_cv_seed,
                "randomize": settings.quality_cv_randomize,
            }
        else:
            self.quality_cv_options = {}

        self.quality_threshold = settings.quality_threshold
        self.quality_cv_threshold = settings.quality_cv_threshold
        super().__init__(
            problem,
            disciplines,
            settings=settings,
            uncertain_space=uncertain_space,
            mdo_formulation_settings=mdo_formulation_settings,
        )
        smaller_is_better = self.quality.smaller_is_better
        self.is_surrogate_quality_bad = gt if smaller_is_better else lt
        self.quality_operators = ("<=", ">") if smaller_is_better else (">=", "<")
        self.threshold = {}
        self.cv_threshold = {}

    def compute_samples(
        self, problem: EvaluationProblem, compute_jacobian: bool = False
    ) -> IODataset:
        """Evaluate the functions of a problem with a DOE algorithm.

        Args:
            problem: The problem.
            compute_jacobian: Whether to compute the Jacobian of the objective.
        """
        doe_algo_settings = self._settings.doe_algo_settings
        doe_algo_settings.eval_jac = compute_jacobian
        doe_algo_settings.evaluate_observable_jacobian = compute_jacobian
        with LoggingContext(logging.getLogger("gemseo")):
            self.__doe_algo.execute(problem, settings=doe_algo_settings)

        io_dataset = problem.to_dataset(export_gradients=True)
        if not self.threshold:
            names_to_sizes = {
                name: len(
                    io_dataset.get_variable_components(io_dataset.output_group, name)
                )
                for name in io_dataset.output_names
            }
            self.threshold = self.__compute_threshold(
                names_to_sizes, self.quality_threshold
            )
            self.cv_threshold = self.__compute_threshold(
                names_to_sizes, self.quality_cv_threshold
            )

        return io_dataset

    def _store_regressor_qualities(self, input_data: RealArray) -> None:
        """Store the qualities of the regressor trained at a point in the database.

        This listener is called when the first output is stored at the input point;
        the qualities of a regressor trained later at this point
        are stored by the function that trains it.

        The last trained regressor can be that of another point,
        e.g. a point perturbed to approximate a gradient by finite differences.
        Nothing is stored when no regressor has been trained at the input point,
        e.g. when only a gradient approximated by centered differences is evaluated.

        Args:
            input_data: The input point.
        """
        data = self.input_data_to_output_data.get(HashableNdarray(input_data))
        if data is not None:
            self.problem.database.store(input_data, data[_qualities_name])

    @staticmethod
    def __compute_threshold(
        names_to_sizes: Mapping[str, int],
        user_threshold: float | Mapping[str, float | RealArray],
    ) -> dict[str, RealArray]:
        """Compute the quality threshold component-wise.

        Args:
            names_to_sizes: The names and sizes of the output variables.
            user_threshold: The quality threshold given by the user.

        Returns:
            The quality threshold component-wise.
        """
        if isinstance(user_threshold, Number):
            threshold = {
                name: full(size, user_threshold)
                for name, size in names_to_sizes.items()
            }
        else:
            threshold = {name: full(size, 0.8) for name, size in names_to_sizes.items()}
            for name, value in user_threshold.items():
                threshold[name][:] = value

        return threshold
