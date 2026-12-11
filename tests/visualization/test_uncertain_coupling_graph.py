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

import warnings
from typing import TYPE_CHECKING

import pytest
from gemseo.discipline import AnalyticDiscipline
from gemseo.doe import CustomDOE_Settings
from gemseo.doe import OT_OPT_LHS_Settings
from gemseo.problem.mdo.sobieski import SobieskiAerodynamics
from gemseo.problem.mdo.sobieski import SobieskiMission
from gemseo.problem.mdo.sobieski import SobieskiProblem
from gemseo.problem.mdo.sobieski import SobieskiPropulsion
from gemseo.problem.mdo.sobieski import SobieskiStructure
from gemseo.space import DesignSpace
from gemseo.util.data_conversion import split_array_to_dict_of_arrays
from gemseo.util.testing.helper import assert_exception
from graphviz import Digraph
from matplotlib import colormaps
from matplotlib.colors import to_hex
from numpy import array
from numpy import sqrt
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal

from gemseo_umdo.visualization.uncertain_coupling_graph import UncertainCouplingGraph

if TYPE_CHECKING:
    from gemseo.problem.mdo.sobieski.discipline import SobieskiDiscipline


@pytest.fixture(scope="module")
def uncertain_space() -> DesignSpace:
    """The uncertain space of the Sobieski's SSBJ problem."""
    design_space = SobieskiProblem().design_space
    design_variable_names = ["x_1", "x_2", "x_3", "x_shared"]
    design_space.filter(design_variable_names)
    optimum_design = split_array_to_dict_of_arrays(
        SobieskiProblem().optimum_design,
        {n: v.size for n, v in design_space.variables.items()},
        design_variable_names,
    )
    space = DesignSpace()
    for name, value in optimum_design.items():
        space.add_variable(
            name,
            size=value.size,
            lower_bound=value * 0.95,
            upper_bound=value * 1.05,
            value=value,
        )
    return space


@pytest.fixture(scope="module")
def disciplines() -> list[SobieskiDiscipline]:
    """The disciplines of the Sobieski's SSBJ problem."""
    return [
        SobieskiAerodynamics(),
        SobieskiStructure(),
        SobieskiPropulsion(),
        SobieskiMission(),
    ]


@pytest.fixture(scope="module")
def uncertain_coupling_graph(disciplines, uncertain_space) -> UncertainCouplingGraph:
    """The uncertain coupling graph of the Sobieski's SSBJ problem."""
    graph = UncertainCouplingGraph(disciplines, uncertain_space)
    graph.sample(OT_OPT_LHS_Settings(n_samples=10))
    return graph


@pytest.fixture(scope="module")
def toy_graph() -> UncertainCouplingGraph:
    """An uncertain coupling graph whose couplings are a = u and b = -u.

    The uncertain variable u is sampled at 1 and 2, then at 3 and 4.
    """
    disciplines = [
        AnalyticDiscipline({"a": "u", "b": "-u"}, name="D1"),
        AnalyticDiscipline({"z": "a+b"}, name="D2"),
    ]
    uncertain_space = DesignSpace()
    uncertain_space.add_variable("u", lower_bound=1.0, upper_bound=4.0)
    graph = UncertainCouplingGraph(disciplines, uncertain_space)
    graph.sample(CustomDOE_Settings(samples=array([[1.0], [2.0]])))
    graph.sample(CustomDOE_Settings(samples=array([[3.0], [4.0]])))
    return graph


def test_dataset(toy_graph):
    """Check that the dataset gathers the samples of all the calls to sample()."""
    dataset = toy_graph.dataset
    assert set(dataset.get_variable_names("inputs")) == {"u"}
    assert set(dataset.get_variable_names("outputs")) == {"a", "b", "z"}
    assert_array_equal(
        dataset.get_view(variable_names="u").to_numpy(), [[1.0], [2.0], [3.0], [4.0]]
    )


@pytest.mark.parametrize(
    ("dispersion_measure", "expected"),
    [
        (UncertainCouplingGraph.DispersionMeasure.CV, sqrt(1.25) / 2.5),
        (UncertainCouplingGraph.DispersionMeasure.QCD, 0.3),
        (lambda x: x.min(0) - x.max(0), 3.0),
        (lambda x: float(x.min() - x.max()), 3.0),
    ],
    ids=["CV", "QCD", "callable", "callable_scalar"],
)
def test_compute_dispersions(toy_graph, dispersion_measure, expected):
    """Check the absolute dispersions.

    The dispersions of b = -u and the opposite of the range are negative
    before taking their absolute values.
    A scalar returned by a function for a variable of size 1 is made 1-d.
    """
    dispersions = toy_graph.compute_dispersions(dispersion_measure)
    assert dispersions.keys() == {"a", "b", "z"}
    assert_allclose(dispersions["a"], [expected], rtol=1e-12, atol=0.0)
    assert_allclose(dispersions["b"], [expected], rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(
    ("dispersion_measure", "variable_names", "absolute_spread_names", "expected"),
    [
        (
            UncertainCouplingGraph.DispersionMeasure.CV,
            ["a", "b"],
            ["b", "z"],
            {"a": sqrt(1.25) / 2.5, "b": sqrt(1.25)},
        ),
        (
            UncertainCouplingGraph.DispersionMeasure.QCD,
            ["a", "b"],
            ["b", "z"],
            {"a": 0.3, "b": 1.5},
        ),
        (UncertainCouplingGraph.DispersionMeasure.QCD, ["b"], ["b"], {"b": 1.5}),
    ],
    ids=["CV", "QCD", "absolute_spread_only"],
)
def test_compute_dispersions_with_absolute_spread(
    toy_graph, dispersion_measure, variable_names, absolute_spread_names, expected
):
    """Check the absolute spread of b, i.e. its standard deviation or its IQR.

    The absolute spread of z is ignored as z is not among the variable names.
    """
    dispersions = toy_graph.compute_dispersions(
        dispersion_measure,
        variable_names=variable_names,
        absolute_spread_names=absolute_spread_names,
    )
    assert dispersions.keys() == expected.keys()
    for name, value in expected.items():
        assert_allclose(dispersions[name], [value], rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dispersion_measure": "cv"},
        {"dispersion_measure": "foo"},
        {"absolute_spread_names": ["foo"]},
        {"absolute_spread_names": ["b"], "dispersion_measure": lambda x: x.std(0)},
        {"dispersion_measure": lambda x: x.std(0)[[0, 0]]},
    ],
    ids=[
        "lower_case_measure_name",
        "unknown_measure_name",
        "unknown_absolute_spread_name",
        "absolute_spread_with_callable_measure",
        "callable_measure_wrong_size",
    ],
)
def test_compute_dispersions_error(toy_graph, kwargs, snapshot):
    """Check the errors raised by compute_dispersions()."""
    with assert_exception(ValueError, snapshot):
        toy_graph.compute_dispersions(**kwargs)


@pytest.mark.parametrize(
    ("absolute_spread_names", "show_values"),
    [(["b"], False), (["b"], True), ((name for name in ["b"]), False)],
    ids=["no_values", "values", "generator"],
)
def test_draw_absolute_spread(toy_graph, absolute_spread_names, show_values, snapshot):
    """Check the dotted edge of b labeled with its absolute spread.

    The absolute spread of b is left out of the scale,
    so a is drawn with the maximum thickness.
    """
    digraph = toy_graph.draw(
        absolute_spread_names=absolute_spread_names, show_values=show_values
    )
    assert digraph.source == snapshot


def test_compute_dispersions_of_uncertain_variable(toy_graph):
    """Check the dispersion of an uncertain variable."""
    dispersions = toy_graph.compute_dispersions(variable_names=["u"])
    assert_allclose(dispersions["u"], [0.3], rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(
    "show_degenerate_couplings", [True, False], ids=["shown", "left_out"]
)
def test_draw_inputs_outputs(toy_graph, show_degenerate_couplings, snapshot):
    """Check the nodes of the input and output variables.

    The output z = a + b = 0 is degenerate,
    so its node is left out with its edge when the degenerate couplings are not shown.
    """
    digraph = toy_graph.draw(
        input_names=["u"],
        output_names=["z"],
        show_degenerate_couplings=show_degenerate_couplings,
    )
    assert digraph.source == snapshot


def test_draw_output_coupling_not_of_interest(toy_graph, snapshot):
    """Check that an output coupling left out of the variable names is not a coupling.

    The coupling b is drawn as an output variable
    but not as a coupling between D1 and D2.
    """
    digraph = toy_graph.draw(variable_names=["a"], output_names=["b"])
    assert digraph.source == snapshot


@pytest.mark.parametrize(
    ("degeneracy_threshold", "dispersion_measure"),
    [
        (1e-6, UncertainCouplingGraph.DispersionMeasure.CV),
        (0.0, UncertainCouplingGraph.DispersionMeasure.CV),
        (1e-6, lambda x: x.std(0) / x.mean(0)),
    ],
    ids=["default", "zero", "callable_measure"],
)
def test_degeneracy_threshold(degeneracy_threshold, dispersion_measure, snapshot):
    """Check the threshold below which a standardized dispersion is degenerate.

    The CV of c is about 1e-9, e.g. the round-off error of a constant output,
    so c is degenerate with the default threshold, but not with a zero threshold
    nor with a dispersion computed by a function.
    """
    disciplines = [
        AnalyticDiscipline({"y": "u", "c": "1 + 1e-9 * u"}, name="D1"),
        AnalyticDiscipline({"z": "y + c"}, name="D2"),
    ]
    uncertain_space = DesignSpace()
    uncertain_space.add_variable("u", lower_bound=1.0, upper_bound=3.0)
    uncertain_coupling_graph = UncertainCouplingGraph(disciplines, uncertain_space)
    uncertain_coupling_graph.sample(
        CustomDOE_Settings(samples=array([[1.0], [2.0], [3.0]]))
    )
    digraph = uncertain_coupling_graph.draw(
        dispersion_measure=dispersion_measure,
        degeneracy_threshold=degeneracy_threshold,
        show_values=True,
    )
    assert digraph.source == snapshot


def test_compute_dispersions_with_variable_names(toy_graph):
    """Check the dispersions of a selection of variables, without duplicates."""
    dispersions = toy_graph.compute_dispersions(variable_names=["b", "a", "b"])
    assert list(dispersions) == ["b", "a"]


def test_dataset_without_samples(disciplines, uncertain_space, snapshot):
    """Check that the dataset requires the samples."""
    uncertain_coupling_graph = UncertainCouplingGraph(disciplines, uncertain_space)
    with assert_exception(ValueError, snapshot):
        uncertain_coupling_graph.dataset  # noqa: B018


def test_compute_dispersions_without_samples(disciplines, uncertain_space, snapshot):
    """Check that compute_dispersions() requires the samples."""
    uncertain_coupling_graph = UncertainCouplingGraph(disciplines, uncertain_space)
    with assert_exception(ValueError, snapshot):
        uncertain_coupling_graph.compute_dispersions()


def test_draw_without_samples(disciplines, uncertain_space, snapshot):
    """Check that draw() requires the samples."""
    uncertain_coupling_graph = UncertainCouplingGraph(disciplines, uncertain_space)
    with assert_exception(ValueError, snapshot):
        uncertain_coupling_graph.draw()


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"maximum_thickness": 10.5},
        {"dispersion_measure": UncertainCouplingGraph.DispersionMeasure.CV},
        {"dispersion_measure": "CV"},
        {"variable_names": ["y_21"]},
        {"dispersion_measure": lambda x: x.std(0)},
        {"edge_encoding": UncertainCouplingGraph.EdgeEncoding.COLOR},
        {
            "edge_encoding": UncertainCouplingGraph.EdgeEncoding.COLOR,
            "color_map": "plasma",
            "color_map_range": (0.0, 0.8),
            "log_scale": True,
        },
        {"show_values": True},
        {"dispersion_measure": lambda x: x.std(0), "show_values": True},
        {"title": ""},
        {"title": "Foo"},
        {
            "input_names": ["x_1", "x_shared"],
            "output_names": ["y_4", "g_1"],
            "show_values": True,
        },
        {
            "input_names": ["x_1", "x_shared"],
            "output_names": ["y_4", "g_1"],
            "edge_encoding": UncertainCouplingGraph.EdgeEncoding.COLOR,
        },
    ],
    ids=[
        "default",
        "maximum_thickness",
        "dispersion_measure",
        "dispersion_measure_name",
        "filter_names",
        "callable_measure",
        "color",
        "color_log_scale",
        "show_values",
        "show_values_callable_measure",
        "no_title",
        "custom_title",
        "inputs_outputs_values",
        "inputs_outputs_color",
    ],
)
def test_draw(uncertain_coupling_graph, kwargs, snapshot):
    """Check the graph drawn by draw()."""
    digraph = uncertain_coupling_graph.draw(**kwargs)
    assert isinstance(digraph, Digraph)
    assert digraph.source == snapshot


def test_log_scale_with_a_single_dispersion(toy_graph, snapshot):
    """Check that a single dispersion is drawn with the last color of the colormap."""
    digraph = toy_graph.draw(
        variable_names=["a"],
        edge_encoding=UncertainCouplingGraph.EdgeEncoding.COLOR,
        log_scale=True,
    )
    assert digraph.source == snapshot


@pytest.mark.parametrize("log_scale", [False, True], ids=["linear", "log"])
@pytest.mark.parametrize(
    ("variable_names", "expected_levels"),
    [(["a", "b", "c"], {"a": 1.0, "c": 0.0}), (["b"], {"b": 1.0})],
    ids=["several", "single"],
)
def test_color_map_range_bounds(log_scale, variable_names, expected_levels):
    """Check the colors of the least and most dispersed couplings.

    The CVs of a = u, b = u + 1 and c = u + 2 are distinct,
    so a gets the upper bound of the color map range and c its lower bound,
    whatever the scale;
    a single coupling gets the upper bound.
    """
    disciplines = [
        AnalyticDiscipline({"a": "u", "b": "u+1", "c": "u+2"}, name="D1"),
        AnalyticDiscipline({"z": "a+b+c"}, name="D2"),
    ]
    uncertain_space = DesignSpace()
    uncertain_space.add_variable("u", lower_bound=1.0, upper_bound=3.0)
    uncertain_coupling_graph = UncertainCouplingGraph(disciplines, uncertain_space)
    uncertain_coupling_graph.sample(
        CustomDOE_Settings(samples=array([[1.0], [2.0], [3.0]]))
    )
    color_map_range = (0.2, 0.9)
    source = uncertain_coupling_graph.draw(
        variable_names=variable_names,
        edge_encoding=UncertainCouplingGraph.EdgeEncoding.COLOR,
        color_map_range=color_map_range,
        log_scale=log_scale,
    ).source
    lower, upper = color_map_range
    for name, level in expected_levels.items():
        color = to_hex(colormaps["YlOrRd"](lower + (upper - lower) * level))
        assert f'label={name} color="{color}"' in source


@pytest.mark.parametrize(
    "kwargs",
    [
        {"log_scale": True},
        {"color_map_range": (-0.1, 1.0)},
        {"color_map_range": (0.8, 0.2)},
        {"color_map_range": (0.0, 1.1)},
        {"input_names": ["a"]},
        {"output_names": ["u"]},
    ],
    ids=[
        "log_scale_without_color",
        "negative_lower",
        "reversed",
        "upper_above_1",
        "input_not_uncertain",
        "output_not_of_interest",
    ],
)
def test_draw_error(toy_graph, kwargs, snapshot):
    """Check the errors raised by draw()."""
    with assert_exception(ValueError, snapshot):
        toy_graph.draw(**kwargs)


def test_no_coupling_names(uncertain_coupling_graph):
    """Check the graph without coupling variables of interest."""
    digraph = uncertain_coupling_graph.draw(variable_names=[])
    assert "->" not in digraph.source


def test_draw_unknown_variable_names(disciplines, uncertain_space, snapshot):
    """Check that draw() rejects the variables not defined at instantiation."""
    uncertain_coupling_graph = UncertainCouplingGraph(
        disciplines, uncertain_space, variable_names=["y_21"]
    )
    with assert_exception(ValueError, snapshot):
        uncertain_coupling_graph.draw(variable_names=["y_21", "y_12"])


def test_compute_dispersions_unknown_variable_names(
    disciplines, uncertain_space, snapshot
):
    """Check that compute_dispersions() rejects the unknown variables."""
    uncertain_coupling_graph = UncertainCouplingGraph(
        disciplines, uncertain_space, variable_names=["y_21"]
    )
    with assert_exception(ValueError, snapshot):
        uncertain_coupling_graph.compute_dispersions(variable_names=["y_21", "y_12"])


@pytest.mark.parametrize(
    "show_degenerate_couplings", [True, False], ids=["shown", "left_out"]
)
@pytest.mark.parametrize(
    "dispersion_measure", list(UncertainCouplingGraph.DispersionMeasure)
)
def test_non_finite_dispersion(dispersion_measure, show_degenerate_couplings, snapshot):
    """Check the thickness of the edges for a non-finite dispersion.

    The coupling variable y has a zero mean and a non-zero standard deviation,
    so its infinite dispersion is drawn with the maximum thickness,
    while w is constant equal to zero,
    so its zero or undefined dispersion is drawn with a gray dashed edge
    or left out.
    The finite dispersion of x is greater than 1 and the largest one,
    so it is also drawn with the maximum thickness,
    and the one of v is drawn proportionally.
    """
    disciplines = [
        AnalyticDiscipline({"y": "u", "x": "u+0.25", "v": "u+4"}, name="D1"),
        AnalyticDiscipline({"w": "0*u"}, name="D2"),
        AnalyticDiscipline({"z": "y+w+x+v"}, name="D3"),
    ]
    uncertain_space = DesignSpace()
    uncertain_space.add_variable("u", lower_bound=-1.0, upper_bound=1.0)
    uncertain_coupling_graph = UncertainCouplingGraph(disciplines, uncertain_space)
    uncertain_coupling_graph.sample(CustomDOE_Settings(samples=array([[-1.0], [1.0]])))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        digraph = uncertain_coupling_graph.draw(
            dispersion_measure=dispersion_measure,
            show_degenerate_couplings=show_degenerate_couplings,
        )

    assert digraph.source == snapshot


@pytest.mark.parametrize(
    "show_degenerate_couplings", [True, False], ids=["shown", "left_out"]
)
@pytest.mark.parametrize(
    "dispersion_measure", list(UncertainCouplingGraph.DispersionMeasure)
)
def test_no_positive_finite_dispersion(
    dispersion_measure, show_degenerate_couplings, snapshot
):
    """Check the thickness of the edges when no dispersion is positive and finite.

    The infinite dispersion of y is drawn with the maximum thickness
    and the zero or undefined dispersion of w with a gray dashed edge or left out,
    although there is no finite dispersion to scale them.
    """
    disciplines = [
        AnalyticDiscipline({"y": "u"}, name="D1"),
        AnalyticDiscipline({"w": "0*u"}, name="D2"),
        AnalyticDiscipline({"z": "y+w"}, name="D3"),
    ]
    uncertain_space = DesignSpace()
    uncertain_space.add_variable("u", lower_bound=-1.0, upper_bound=1.0)
    uncertain_coupling_graph = UncertainCouplingGraph(disciplines, uncertain_space)
    uncertain_coupling_graph.sample(CustomDOE_Settings(samples=array([[-1.0], [1.0]])))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        digraph = uncertain_coupling_graph.draw(
            maximum_thickness=10,
            dispersion_measure=dispersion_measure,
            show_degenerate_couplings=show_degenerate_couplings,
        )

    assert digraph.source == snapshot


@pytest.mark.parametrize(
    "variable_names",
    [["y_21"], (name for name in ["y_21"])],
    ids=["list", "generator"],
)
def test_output_names(disciplines, uncertain_space, variable_names, snapshot):
    """Check the graph drawn with custom output names set at instantiation."""
    uncertain_coupling_graph = UncertainCouplingGraph(
        disciplines, uncertain_space, variable_names=variable_names
    )
    uncertain_coupling_graph.sample(OT_OPT_LHS_Settings(n_samples=10))
    assert uncertain_coupling_graph.draw().source == snapshot


def test_repeated_sampling(disciplines, uncertain_space, snapshot):
    """Check that the dispersion is estimated from all the samples."""
    uncertain_coupling_graph = UncertainCouplingGraph(
        disciplines, uncertain_space, variable_names=["y_21"]
    )
    uncertain_coupling_graph.sample(OT_OPT_LHS_Settings(n_samples=10))
    uncertain_coupling_graph.sample(OT_OPT_LHS_Settings(n_samples=7, seed=3))
    assert uncertain_coupling_graph.draw().source == snapshot


def test_self_coupled(snapshot):
    """Check the graph drawn with a self-coupled discipline."""
    disciplines = [
        AnalyticDiscipline({"x": "(x+u)/2", "y": "u"}, name="D1"),
        AnalyticDiscipline({"z": "y"}, name="D2"),
    ]
    uncertain_space = DesignSpace()
    uncertain_space.add_variable("u", lower_bound=0.0, upper_bound=1)
    uncertain_coupling_graph = UncertainCouplingGraph(disciplines, uncertain_space)
    uncertain_coupling_graph.sample(OT_OPT_LHS_Settings(n_samples=10))
    assert uncertain_coupling_graph.draw(maximum_thickness=0.1).source == snapshot


def test_several_couplings_per_edge(snapshot):
    """Check that the couplings of an edge are drawn in alphabetical order."""
    disciplines = [
        AnalyticDiscipline({"c": "u", "a": "2*u", "b": "3*u"}, name="D1"),
        AnalyticDiscipline({"z": "a+b+c"}, name="D2"),
    ]
    uncertain_space = DesignSpace()
    uncertain_space.add_variable("u", lower_bound=1.0, upper_bound=3.0)
    uncertain_coupling_graph = UncertainCouplingGraph(disciplines, uncertain_space)
    uncertain_coupling_graph.sample(
        CustomDOE_Settings(samples=array([[1.0], [2.0], [3.0]]))
    )
    assert uncertain_coupling_graph.draw().source == snapshot
