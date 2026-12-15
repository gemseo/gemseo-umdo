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
from numpy import nan
from numpy import sqrt
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal

from gemseo_umdo.visualization._edge_encoding.color_encoding_settings import (
    ColorEncodingSettings,
)
from gemseo_umdo.visualization._edge_encoding.thickness_encoding_settings import (
    ThicknessEncodingSettings,
)
from gemseo_umdo.visualization.uncertain_coupling_graph import UncertainCouplingGraph

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence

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


def _create_graph(
    *expressions: Mapping[str, str],
    samples: Sequence[float] = (1.0, 2.0, 3.0),
    bounds: tuple[float, float] | None = None,
) -> UncertainCouplingGraph:
    """Create and sample an uncertain coupling graph of analytic disciplines.

    Args:
        *expressions: The expressions of the disciplines named D1, D2, ...
        samples: The values of u at which the disciplines are sampled.
        bounds: The bounds of the scalar uncertain variable u.
            If `None`, use the smallest and largest samples.

    Returns:
        The sampled uncertain coupling graph.
    """
    disciplines = [
        AnalyticDiscipline(expressions_, name=f"D{i}")
        for i, expressions_ in enumerate(expressions, 1)
    ]
    uncertain_space = DesignSpace()
    lower_bound, upper_bound = (
        (min(samples), max(samples)) if bounds is None else bounds
    )
    uncertain_space.add_variable("u", lower_bound=lower_bound, upper_bound=upper_bound)
    graph = UncertainCouplingGraph(disciplines, uncertain_space)
    graph.sample(CustomDOE_Settings(samples=array(samples)[:, None]))
    return graph


@pytest.fixture(scope="module")
def toy_graph() -> UncertainCouplingGraph:
    """An uncertain coupling graph whose couplings are a = u and b = -u.

    The uncertain variable u is sampled at 1 and 2, then at 3 and 4.
    """
    graph = _create_graph(
        {"a": "u", "b": "-u"}, {"z": "a+b"}, samples=(1.0, 2.0), bounds=(1.0, 4.0)
    )
    graph.sample(CustomDOE_Settings(samples=array([[3.0], [4.0]])))
    return graph


def test_to_dataset(toy_graph):
    """Check that to_dataset() gathers the samples of all the calls to sample()."""
    dataset = toy_graph.to_dataset()
    assert set(dataset.get_variable_names("inputs")) == {"u"}
    assert set(dataset.get_variable_names("outputs")) == {"a", "b", "z"}
    assert_array_equal(
        dataset.get_view(variable_names="u").to_numpy(), [[1.0], [2.0], [3.0], [4.0]]
    )


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (
            {"dispersion_measure": UncertainCouplingGraph.DispersionMeasure.CV},
            {"a": sqrt(1.25) / 2.5, "b": sqrt(1.25) / 2.5, "z": nan},
        ),
        (
            {"dispersion_measure": UncertainCouplingGraph.DispersionMeasure.QCD},
            {"a": 0.3, "b": 0.3, "z": nan},
        ),
        (
            {"dispersion_measure": lambda x: x.min(0) - x.max(0)},
            {"a": 3.0, "b": 3.0, "z": 0.0},
        ),
        (
            {"dispersion_measure": lambda x: float(x.min() - x.max())},
            {"a": 3.0, "b": 3.0, "z": 0.0},
        ),
        (
            {
                "dispersion_measure": UncertainCouplingGraph.DispersionMeasure.CV,
                "variable_names": ["a", "b"],
                "absolute_spread_names": ["b", "z"],
            },
            {"a": sqrt(1.25) / 2.5, "b": sqrt(1.25)},
        ),
        (
            {
                "dispersion_measure": UncertainCouplingGraph.DispersionMeasure.QCD,
                "variable_names": ["a", "b"],
                "absolute_spread_names": ["b", "z"],
            },
            {"a": 0.3, "b": 1.5},
        ),
        ({"variable_names": ["b"], "absolute_spread_names": ["b"]}, {"b": 1.5}),
        ({"variable_names": ["u"]}, {"u": 0.3}),
        (
            {
                "dispersion_measure": lambda x: x.max(0) - x.min(0),
                "variable_names": ["a"],
                "absolute_spread_names": ["b"],
            },
            {"a": 3.0},
        ),
    ],
    ids=[
        "CV",
        "QCD",
        "callable",
        "callable_scalar",
        "CV_absolute_spread",
        "QCD_absolute_spread",
        "absolute_spread_only",
        "uncertain_variable",
        "callable_without_absolute_spread",
    ],
)
def test_compute_dispersions(toy_graph, kwargs, expected):
    """Check the dispersions.

    The dispersions of b = -u and the opposite of the range are negative
    before taking their absolute values.
    The standardized dispersions of z = a + b = 0 are undefined.
    A scalar returned by a function for a variable of size 1 is made 1-d.
    The absolute spread of b is its standard deviation or its IQR.
    The absolute spread of a variable that is not computed is ignored,
    even when a function computes the dispersion.
    The uncertain variable u can be selected.
    """
    dispersions = toy_graph.compute_dispersions(**kwargs)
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
        {"variable_names": ["a", "foo"]},
    ],
    ids=[
        "lower_case_measure_name",
        "unknown_measure_name",
        "unknown_absolute_spread_name",
        "absolute_spread_with_callable_measure",
        "callable_measure_wrong_size",
        "unknown_variable_name",
    ],
)
def test_compute_dispersions_error(toy_graph, kwargs, snapshot):
    """Check the errors raised by compute_dispersions()."""
    with assert_exception(ValueError, snapshot):
        toy_graph.compute_dispersions(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"absolute_spread_names": ["b"]},
        {"absolute_spread_names": ["b"], "show_values": True},
        {"absolute_spread_names": (name for name in ["b"])},
        {"input_names": ["u"], "output_names": ["z"]},
        {
            "input_names": ["u"],
            "output_names": ["z"],
            "show_degenerate_couplings": False,
        },
        {"coupling_names": ["a"], "output_names": ["b"]},
        {"output_names": ["z"], "edge_encoding": ColorEncodingSettings()},
        {
            "output_names": ["z"],
            "edge_encoding": ColorEncodingSettings(thickness=0.5),
        },
    ],
    ids=[
        "absolute_spread",
        "absolute_spread_values",
        "absolute_spread_generator",
        "inputs_outputs",
        "inputs_outputs_without_degenerate",
        "output_coupling_not_of_interest",
        "color_degenerate",
        "thin_color_degenerate",
    ],
)
def test_draw_toy_graph(toy_graph, kwargs, snapshot):
    """Check the graph drawn by draw() for the toy problem.

    The absolute spread of b is drawn with a dotted edge labeled with its value
    and left out of the scale,
    so a is drawn with the maximum thickness.
    The output z = a + b = 0 is degenerate,
    so its node is left out with its edge when the degenerate couplings are not shown.
    Its edge is never thicker than the edges encoding a dispersion.
    An output coupling left out of the coupling names, e.g. b,
    is drawn as an output variable but not as a coupling between D1 and D2.
    """
    digraph = toy_graph.draw(**kwargs)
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
def test_draw_degeneracy_threshold(degeneracy_threshold, dispersion_measure, snapshot):
    """Check the threshold below which a standardized dispersion is degenerate.

    The CV of c is about 1e-9, e.g. the round-off error of a constant output,
    so c is degenerate with the default threshold,
    but not with a zero threshold
    nor with a dispersion computed by a function.
    """
    uncertain_coupling_graph = _create_graph(
        {"y": "u", "c": "1 + 1e-9 * u"}, {"z": "y + c"}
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


@pytest.mark.parametrize(
    "use_samples",
    [
        UncertainCouplingGraph.to_dataset,
        UncertainCouplingGraph.compute_dispersions,
        lambda graph: graph.compute_dispersions(variable_names=()),
        UncertainCouplingGraph.draw,
        lambda graph: graph.draw(coupling_names=()),
    ],
    ids=[
        "to_dataset",
        "compute_dispersions",
        "compute_dispersions_without_variables",
        "draw",
        "draw_without_variables",
    ],
)
def test_sample_required(disciplines, uncertain_space, use_samples, snapshot):
    """Check that sample() must be called before using the samples."""
    uncertain_coupling_graph = UncertainCouplingGraph(disciplines, uncertain_space)
    with assert_exception(ValueError, snapshot):
        use_samples(uncertain_coupling_graph)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"edge_encoding": ThicknessEncodingSettings(maximum_thickness=10.5)},
        {"edge_encoding": ThicknessEncodingSettings(minimum_thickness=1.0)},
        {"dispersion_measure": UncertainCouplingGraph.DispersionMeasure.CV},
        {"dispersion_measure": "CV"},
        {"coupling_names": ["y_21"]},
        {"dispersion_measure": lambda x: x.std(0)},
        {"edge_encoding": ColorEncodingSettings()},
        {
            "edge_encoding": ColorEncodingSettings(
                color_map="plasma", color_map_range=(0.0, 0.8), log_scale=True
            )
        },
        {"edge_encoding": ColorEncodingSettings(thickness=1.5)},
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
            "edge_encoding": ColorEncodingSettings(),
        },
    ],
    ids=[
        "default",
        "maximum_thickness",
        "minimum_thickness",
        "dispersion_measure",
        "dispersion_measure_name",
        "filter_names",
        "callable_measure",
        "color",
        "color_log_scale",
        "color_thickness",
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


@pytest.mark.parametrize("log_scale", [False, True], ids=["linear", "log"])
@pytest.mark.parametrize(
    ("coupling_names", "expected_levels"),
    [(["a", "b", "c"], {"a": 1.0, "c": 0.0}), (["b"], {"b": 1.0})],
    ids=["several", "single"],
)
def test_draw_color_map_range_bounds(log_scale, coupling_names, expected_levels):
    """Check the colors of the least and most dispersed couplings.

    The CVs of a = u, b = u + 1 and c = u + 2 are distinct,
    so a gets the upper bound of the color map range and c its lower bound,
    whatever the scale;
    a single coupling gets the upper bound.
    """
    uncertain_coupling_graph = _create_graph(
        {"a": "u", "b": "u+1", "c": "u+2"}, {"z": "a+b+c"}
    )
    color_map_range = (0.2, 0.9)
    source = uncertain_coupling_graph.draw(
        coupling_names=coupling_names,
        edge_encoding=ColorEncodingSettings(
            color_map_range=color_map_range, log_scale=log_scale
        ),
    ).source
    lower, upper = color_map_range
    for name, level in expected_levels.items():
        color = to_hex(colormaps["YlOrRd"](lower + (upper - lower) * level))
        assert f'label={name} color="{color}"' in source


@pytest.mark.parametrize(
    "kwargs",
    [
        {"input_names": ["a"]},
        {"output_names": ["u"]},
        {"coupling_names": ["a", "foo"]},
    ],
    ids=[
        "input_not_uncertain",
        "output_not_of_interest",
        "coupling_not_of_interest",
    ],
)
def test_draw_error(toy_graph, kwargs, snapshot):
    """Check the errors raised by draw()."""
    with assert_exception(ValueError, snapshot):
        toy_graph.draw(**kwargs)


@pytest.mark.parametrize(
    "create_settings",
    [
        lambda: ThicknessEncodingSettings(maximum_thickness=0.0),
        lambda: ThicknessEncodingSettings(minimum_thickness=-0.1),
        lambda: ColorEncodingSettings(thickness=0.0),
        lambda: ColorEncodingSettings(color_map="YlOrRed"),
        lambda: ColorEncodingSettings(color_map_range=(-0.1, 1.0)),
        lambda: ColorEncodingSettings(color_map_range=(0.8, 0.2)),
        lambda: ColorEncodingSettings(color_map_range=(0.0, 1.1)),
    ],
    ids=[
        "zero_maximum_thickness",
        "negative_minimum_thickness",
        "zero_thickness",
        "unknown_color_map",
        "negative_lower",
        "reversed",
        "upper_above_1",
    ],
)
def test_edge_encoding_settings_error(create_settings, snapshot):
    """Check the errors raised by the settings of the edge encodings."""
    with assert_exception(ValueError, snapshot):
        create_settings()


def test_edge_encoding_settings_frozen(snapshot):
    """Check that the settings of the edge encodings are frozen."""
    settings = ColorEncodingSettings()
    with assert_exception(ValueError, snapshot):
        settings.log_scale = True


def test_no_coupling_names(uncertain_coupling_graph):
    """Check the graph without coupling variables of interest."""
    digraph = uncertain_coupling_graph.draw(coupling_names=[])
    assert "->" not in digraph.source


@pytest.mark.parametrize(
    "show_degenerate_couplings", [True, False], ids=["shown", "left_out"]
)
@pytest.mark.parametrize(
    "dispersion_measure", list(UncertainCouplingGraph.DispersionMeasure)
)
@pytest.mark.parametrize(
    ("expressions", "edge_encoding"),
    [
        (
            ({"y": "u", "x": "u+0.25", "v": "u+4"}, {"w": "0*u"}, {"z": "y+w+x+v"}),
            ThicknessEncodingSettings(),
        ),
        (
            ({"y": "u"}, {"w": "0*u"}, {"z": "y+w"}),
            ThicknessEncodingSettings(maximum_thickness=10),
        ),
    ],
    ids=["finite", "no_positive_finite"],
)
def test_non_finite_dispersion(
    expressions, edge_encoding, dispersion_measure, show_degenerate_couplings, snapshot
):
    """Check the thickness of the edges for non-finite dispersions.

    The coupling variable y has a zero mean and a non-zero standard deviation,
    so its infinite dispersion is drawn with the maximum thickness,
    while w is constant equal to zero,
    so its zero or undefined dispersion is drawn with a gray dashed edge
    or left out,
    even when there is no positive finite dispersion to scale them.
    The finite dispersion of x is greater than 1 and the largest one,
    so it is also drawn with the maximum thickness,
    and the one of v is drawn proportionally.
    """
    uncertain_coupling_graph = _create_graph(*expressions, samples=(-1.0, 1.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        digraph = uncertain_coupling_graph.draw(
            edge_encoding=edge_encoding,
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
    uncertain_coupling_graph = _create_graph(
        {"x": "(x+u)/2", "y": "u"}, {"z": "y"}, samples=(0.0, 0.5, 1.0)
    )
    assert (
        uncertain_coupling_graph.draw(
            edge_encoding=ThicknessEncodingSettings(maximum_thickness=0.1)
        ).source
        == snapshot
    )


def test_several_couplings_per_edge(snapshot):
    """Check that the couplings of an edge are drawn in alphabetical order."""
    uncertain_coupling_graph = _create_graph(
        {"c": "u", "a": "2*u", "b": "3*u"}, {"z": "a+b+c"}
    )
    assert uncertain_coupling_graph.draw().source == snapshot
