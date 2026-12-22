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
"""A function to compute a statistic from `PCE`.

See also [PCE][gemseo_umdo.formulation.pce.PCE].
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import Final
from typing import TypeAlias
from typing import TypeVar

from gemseo.machine_learning.regression.model.factory import RegressorFactory
from gemseo.util.data_conversion import split_array_to_dict_of_arrays as array_to_dict
from numpy import array
from numpy import vstack
from scipy.linalg import solve

from gemseo_umdo.formulation._function.surrogate import StatisticFunctionForSurrogate
from gemseo_umdo.formulation.estimator.pce.base import PCEStatistic

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import MutableMapping

    from gemseo.machine_learning.regression.core.base_fce import BaseFCERegressor
    from gemseo.util.typing import RealArray

    from gemseo_umdo.formulation.pce import PCE


PCET = TypeVar("PCET", bound="PCE")

_fce_name: Final[str] = "fce"
"""The name of the functional chaos expansion in the data.

It is stored when the Jacobians of the statistics are approximated
so that these approximations are only computed when required.
"""

_jac_key: Final[str] = "jac"
"""The second part of the key of the Jacobian of a statistic of the PCE in the data.

The first part is the statistic.
"""

_with_gradient_name: Final[str] = "with_gradient"
"""The name of whether the functional chaos expansion learns from the gradients.

It is stored in the data
to explain why the functional chaos expansion has not learned an output.
"""

_DataKey: TypeAlias = PCEStatistic | tuple[PCEStatistic, str] | str
"""The type of the keys of the data.

A statistic of the PCE,
the pair identifying its Jacobian
or the name of another item, e.g. the functional chaos expansion.
"""


class StatisticFunctionForPCE(StatisticFunctionForSurrogate[PCET]):
    """A function to compute a statistic from `PCE`."""

    _can_estimate_jacobian: ClassVar[bool] = True

    def _compute_statistic_estimation(self, data: Mapping[_DataKey, Any]) -> RealArray:
        self.__check_learned_output(data)
        function_name = self._output_name
        estimator = self._statistic_estimator
        return estimator.estimate_statistic(*[
            data[statistic][function_name] for statistic in estimator.pce_statistics
        ])

    def _compute_statistic_jacobian_estimation(
        self, data: MutableMapping[_DataKey, Any]
    ) -> RealArray:
        self.__check_learned_output(data)
        fce = data.get(_fce_name)
        if fce is not None:
            # The data are shared by the statistics at the same input point,
            # so the Jacobians are approximated once for all of them.
            self.__store_jacobians(data, fce, *self.__approximate_jacobians(fce))
            # The regressor is removed only once the Jacobians are stored
            # so that a failed approximation can be tried again.
            del data[_fce_name]

        function_name = self._output_name
        estimator = self._statistic_estimator
        return estimator.compute_jacobian(*[
            data[statistic, _jac_key][function_name]
            for statistic in estimator.pce_statistics
        ])

    def _compute_data_for_statistic_estimation(
        self, input_data: RealArray, estimate_jacobian: bool
    ) -> dict[_DataKey, Any]:
        pce_formulation = self._umdo_formulation
        settings = pce_formulation._settings
        regressor_settings = settings.regressor_settings
        if regressor_settings.learn_jacobian_data:
            # FCE(u) trained from samples of df(x,u)du (i.e. gradient-enhanced FCE)
            problem = pce_formulation.auxiliary_mdo_formulation.problem
            compute_jacobian = True
        elif estimate_jacobian and not settings.approximate_statistics_jacobians:
            # FCE(u) trained from samples of df(x,u)dx
            problem = pce_formulation.mdo_formulation.problem
            compute_jacobian = True
        else:
            # Standard FCE(u) trained without samples of derivatives
            problem = pce_formulation.mdo_formulation.problem
            compute_jacobian = False

        samples = pce_formulation.compute_samples(problem, compute_jacobian)

        regressor_settings.use_special_jacobian_data = (
            estimate_jacobian and not settings.approximate_statistics_jacobians
        )
        fce = RegressorFactory().create(
            regressor_settings.target_class_name,
            samples,
            settings=regressor_settings,
        )
        fce.learn()

        # Store the output data.
        sizes = fce.sizes
        output_names = fce.output_names
        data = {
            PCEStatistic.MEAN: array_to_dict(fce.mean, sizes, output_names),
            PCEStatistic.STANDARD_DEVIATION: array_to_dict(
                fce.standard_deviation, sizes, output_names
            ),
            PCEStatistic.VARIANCE: array_to_dict(fce.variance, sizes, output_names),
            _with_gradient_name: compute_jacobian,
        }
        if estimate_jacobian:
            if settings.approximate_statistics_jacobians:
                # The approximation of the Jacobians is costly,
                # so it is computed only at the first request of a Jacobian,
                # e.g. not at the line search points of a gradient-based optimizer.
                data[_fce_name] = fce
            else:
                self.__store_jacobians(
                    data,
                    fce,
                    fce.mean_jacobian_wrt_special_variables,
                    fce.standard_deviation_jacobian_wrt_special_variables,
                    fce.variance_jacobian_wrt_special_variables,
                )

        self._log_regressor_quality(fce, input_data)
        return data

    def __check_learned_output(self, data: Mapping[_DataKey, Any]) -> None:
        """Check that the functional chaos expansion has learned the output of interest.

        Args:
            data: The data.
        """
        self._check_learned_output(
            data[PCEStatistic.MEAN], with_gradient=data[_with_gradient_name]
        )

    @staticmethod
    def __store_jacobians(
        data: MutableMapping[_DataKey, Any],
        fce: BaseFCERegressor,
        jac_mean: RealArray,
        jac_std: RealArray,
        jac_var: RealArray,
    ) -> None:
        """Store the Jacobians of the statistics in the data.

        Args:
            data: The data.
            fce: The functional chaos expansion.
            jac_mean: The Jacobian of the mean.
            jac_std: The Jacobian of the standard deviation.
            jac_var: The Jacobian of the variance.
        """
        sizes = fce.sizes
        output_names = fce.output_names
        for statistic, jac in (
            (PCEStatistic.MEAN, jac_mean),
            (PCEStatistic.STANDARD_DEVIATION, jac_std),
            (PCEStatistic.VARIANCE, jac_var),
        ):
            data[statistic, _jac_key] = {
                k: v.T for k, v in array_to_dict(jac.T, sizes, output_names).items()
            }

    def __approximate_jacobians(
        self, fce_regressor: BaseFCERegressor
    ) -> tuple[RealArray, RealArray, RealArray]:
        """Approximate the Jacobians of mean, variance and standard deviation.

        Args:
            fce_regressor: A functional chaos expansion regressor.

        Returns:
            The Jacobian of the mean,
            the Jacobian of the standard deviation
            and the Jacobian of the variance.
        """
        differentiation_step = self._umdo_formulation._settings.differentiation_step

        mean_down = []
        var_down = []
        mean_up = []
        var_up = []

        data = fce_regressor.learning_set
        indices = fce_regressor.learning_samples_indices
        input_samples = data.input_dataset.get_view(indices=indices).to_numpy()
        output_samples = data.output_dataset.get_view(indices=indices).to_numpy()
        if fce_regressor._jacobian_data is not None:
            jacobian_samples = fce_regressor._create_jacobian_for_linear_model_fitting(
                input_samples
            )

        # Original training set: (u_i(1), ..., u_i(d), y_i)_{i=1...N}
        i = 0
        for input_name in fce_regressor.input_names:
            for _ in range(fce_regressor.sizes[input_name]):
                input_samples_i = input_samples.copy()
                for step, mean_, var_ in (
                    # (u_i(1), ..., u_i(j-1), u(j)+ε, u_i(j+1), ..., u_i(d), y_i)_i
                    (differentiation_step, mean_down, var_down),
                    # (u_i(1), ..., u_i(j-1), u(j)-ε, u_i(j+1), ..., u_i(d), y_i)_i
                    # In the following, the use of -2ε instead of -ε is intentional:
                    # we are working on a copy of u(j) that we overwrite successively.
                    (-2 * differentiation_step, mean_up, var_up),
                ):
                    input_samples_i[:, i] += step
                    features = fce_regressor._evaluate_basis_functions(input_samples_i)
                    if fce_regressor._settings.learn_jacobian_data:
                        features = vstack(features)
                        observations = vstack((output_samples, jacobian_samples))
                    else:
                        features = features[0]
                        observations = output_samples
                    coefficients = (
                        solve(
                            features.T @ features,
                            features.T,
                            overwrite_a=True,
                            overwrite_b=True,
                            assume_a="sym",
                        )
                        @ observations
                    )
                    mean_.append(coefficients[0, :])
                    var_.append((coefficients[1:, :] ** 2).sum(axis=0))

                i += 1

        mean_down = array(mean_down).T
        var_down = array(var_down).T
        mean_up = array(mean_up).T
        var_up = array(var_up).T

        # statistic_jacobian = (stat(x+ε)-stat(x-ε))/(2ε)
        two_steps = 2 * differentiation_step
        mean_jacobian = (mean_up - mean_down) / two_steps
        variance_jacobian = (var_up - var_down) / two_steps
        standard_deviation_jacobian = (var_up**0.5 - var_down**0.5) / two_steps
        return mean_jacobian, standard_deviation_jacobian, variance_jacobian
