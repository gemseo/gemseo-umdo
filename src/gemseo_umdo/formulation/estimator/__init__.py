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
"""Estimators of statistics associated with a U-MDO formulation.

There is one subpackage per statistic estimation technique,
with a base estimator in its module `base`
and one estimator per statistic,
e.g.
[BaseSamplingEstimator][gemseo_umdo.formulation.estimator.sampling.base.BaseSamplingEstimator]
and [Mean][gemseo_umdo.formulation.estimator.sampling.mean.Mean].

To add a statistic `Foo`,
derive an estimator `Foo` from the base estimator of each technique supporting it,
in a module found by GEMSEO;
see the note "Add a statistic" of the [explanations][statistic-settings].
"""

from __future__ import annotations
