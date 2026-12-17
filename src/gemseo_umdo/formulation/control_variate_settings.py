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
"""Settings for the control variate-based U-MDO formulation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gemseo.doe import OT_OPT_LHS_Settings
from gemseo.doe.core.base_doe_settings import BaseDOESettings
from gemseo.machine_learning.regression.core.base_regressor_settings import (
    BaseRegressorSettings,
)
from gemseo.util.seeder import seed
from pydantic import Field
from pydantic import NonNegativeInt
from pydantic import model_validator

from gemseo_umdo.formulation.core.base_surrogate_settings import (
    BaseSurrogateWithMCStatistics_Settings,
)
from gemseo_umdo.formulation.sampling_settings import Sampling_Settings

if TYPE_CHECKING:
    from typing import Self


class ControlVariate_Settings(  # noqa: N801
    Sampling_Settings, BaseSurrogateWithMCStatistics_Settings
):
    """The settings for the control variate-based U-MDO formulation.

    The DOE settings for creating the training dataset are defined
    using ``regressor_doe_algo_settings``.
    The statistics of the surrogate are estimated by Monte Carlo sampling
    using ``regressor_n_samples`` and ``regressor_sampling_seed``.
    """

    regressor_doe_algo_settings: BaseDOESettings = Field(
        default=OT_OPT_LHS_Settings(n_samples=10, seed=seed + 1),
        description=(
            """The DOE settings for creating the training dataset for the regressor.

This field is ignored when ``regressor_settings`` is ``None``.
"""
        ),
    )

    regressor_settings: BaseRegressorSettings | None = Field(
        default=None,
        description="""The settings of the regressor used by the control variates.

If ``None``, the control variates use first-order Taylor polynomials.""",
    )

    regressor_sampling_seed: NonNegativeInt = Field(
        default=seed + 2,
        description="""The seed of the Monte Carlo sampling
of the large sample of the uncertain variables
at which the control variates are predicted
to estimate a probability or, with a regressor, a variance.

It must differ from the seed of `doe_algo_settings`, if any,
as a DOE algorithm drawing its samples like the large sample,
e.g. `MC`, would then generate the first samples of the large sample.""",
    )

    @model_validator(mode="after")
    def __validate_seeds(self) -> Self:
        """Validate the seeds."""
        if (
            "seed" in type(self.doe_algo_settings).model_fields
            and "seed" in type(self.regressor_doe_algo_settings).model_fields
            and self.doe_algo_settings.target_class_name
            == self.regressor_doe_algo_settings.target_class_name
            and self.doe_algo_settings.seed == self.regressor_doe_algo_settings.seed
        ):
            msg = (
                "The seed for sampling and the seed for creating the training dataset "
                f"must be different; both are {self.doe_algo_settings.seed}."
            )
            raise ValueError(msg)

        if (
            "seed" in type(self.doe_algo_settings).model_fields
            and self.doe_algo_settings.seed == self.regressor_sampling_seed
        ):
            msg = (
                "The seed for sampling and the seed for drawing "
                "the large sample of the uncertain variables must be different; "
                f"both are {self.regressor_sampling_seed}."
            )
            raise ValueError(msg)

        return self
