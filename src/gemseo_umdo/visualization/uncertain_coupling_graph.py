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
"""An uncertain coupling graph."""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum
from enum import StrEnum
from enum import auto
from typing import TYPE_CHECKING
from typing import Final
from typing import TypeAlias

from gemseo.core.dependency_graph import DependencyGraph
from gemseo.post.graph import draw_coupling_graph
from gemseo.scenario import EvaluationScenario
from gemseo.uncertainty.statistic.empirical import EmpiricalStatistics
from gemseo.util.discipline import get_all_outputs
from gemseo.util.string import pretty_repr
from gemseo.util.string import repr_variable
from gemseo.util.typing import RealArray
from matplotlib import colormaps
from matplotlib.colors import to_hex
from numpy import absolute
from numpy import asarray
from numpy import errstate
from numpy import isfinite
from numpy import isinf
from numpy import isnan
from numpy import log10

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Sequence

    from gemseo.core.discipline.base_discipline import BaseDiscipline
    from gemseo.dataset.dataset import Dataset
    from gemseo.discipline import Discipline
    from gemseo.doe.core.base_doe_settings import BaseDOESettings
    from gemseo.space.base import BaseVariableSpace
    from graphviz import Digraph

DispersionFunction: TypeAlias = Callable[[RealArray], RealArray | float]
"""A function computing the dispersion of a variable from its sample.

It takes the sample of a variable, shaped as `(n_samples, size)`,
and returns its dispersion, shaped as `(size,)`,
or as any shape with `size` elements, e.g. a scalar for a variable of size 1.
"""


class UncertainCouplingGraph:
    """An uncertain coupling graph.

    A coupling graph whose disciplines are represented by nodes
    and coupling variables by edges
    whose thickness or color shows their dispersion.

    The dispersion is computed using a
    [DispersionMeasure][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.DispersionMeasure]
    such as the coefficient of variation (CV)
    or the quartile coefficient of dispersion (QCD).

    To be used as:

    1. Instantiate an
       [UncertainCouplingGraph][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph].
    2. Sample the multidisciplinary system, using
       [sample()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.sample].
    3. Draw the coupling graph for a given dispersion measure, using
       [draw()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.draw],
       which returns a
       [graphviz.Digraph](https://graphviz.readthedocs.io/en/stable/api.html#graphviz.Digraph),
       displayed in a Jupyter notebook
       and saved to a file with
       [save_graph()][gemseo.post.graph.save_graph],
       e.g. `save_graph(graph.draw(), "graph.pdf")`,
       or with its `render()` method.

    If you want to change the dispersion measure or filter the variables,
    repeat Step 3 with another dispersion measure or a list of variable names.

    The values of the dispersions are given by
    [compute_dispersions()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.compute_dispersions]
    and the samples by
    [dataset][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.dataset],
    e.g. to estimate other statistics without sampling again.

    If you want to improve the estimations of the statistics,
    repeat Step 2 with additional evaluations and Step 3.
    """

    class DispersionMeasure(StrEnum):
        """A dispersion measure."""

        CV = "CV"
        QCD = "QCD"

    class EdgeEncoding(Enum):
        """The encoding of the dispersion of a coupling variable by its edges."""

        THICKNESS = auto()
        """The thickness of the edge is proportional to the dispersion."""

        COLOR = auto()
        """The color of the edge is given by the dispersion on a colormap."""

    def __init__(
        self,
        disciplines: Sequence[Discipline],
        uncertain_space: BaseVariableSpace,
        variable_names: Iterable[str] | None = None,
    ) -> None:
        """
        Args:
            disciplines: The coupled disciplines.
            uncertain_space: The space of the uncertain variables.
            variable_names: The names of the coupling variables of interest.
                If `None`, use all the coupling variables.
        """  # noqa: D205 D212 D415
        if variable_names is None:
            self.__output_names = get_all_outputs(disciplines)
        else:
            self.__output_names = tuple(variable_names)

        self.__uncertain_names = tuple(uncertain_space)

        self.__scenario = EvaluationScenario(disciplines, uncertain_space)
        for output_name in self.__output_names:
            self.__scenario.add_observable(output_name)

    def sample(self, algorithm_settings: BaseDOESettings) -> None:
        """Sample the multidisciplinary system.

        Args:
            algorithm_settings: The settings of the DOE algorithm,
                e.g. `OT_OPT_LHS_Settings(n_samples=100)`.
        """
        self.__scenario.execute(algorithm_settings)

    @property
    def dataset(self) -> Dataset:
        """The samples of the uncertain variables and of the variables of interest.

        They gather the samples of all the calls to
        [sample()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.sample],
        the uncertain variables in the group `"inputs"`
        and the variables of interest in the group `"outputs"`.

        Raises:
            ValueError: When the multidisciplinary system has not been sampled.
        """
        problem = self.__scenario.formulation.problem
        if not len(problem.database):
            msg = (
                "The multidisciplinary system must be sampled with sample() "
                "before using its samples."
            )
            raise ValueError(msg)

        # EvaluationScenario.to_dataset() exports only the samples of the last run,
        # whereas the database of its problem accumulates those of all the runs.
        return problem.to_dataset()

    def compute_dispersions(
        self,
        dispersion_measure: DispersionMeasure
        | str
        | DispersionFunction = DispersionMeasure.QCD,
        variable_names: Iterable[str] | None = None,
        absolute_spread_names: Iterable[str] = (),
    ) -> dict[str, RealArray]:
        """Compute the absolute dispersions of variables.

        Args:
            dispersion_measure: A standardized measure of dispersion, or its name,
                e.g. `"CV"`,
                or a function computing the dispersion of a variable from its sample.
            variable_names: The names of the variables,
                among the uncertain variables
                and the variables of interest defined at instantiation.
                If `None`,
                use all the variables of interest defined at instantiation.
            absolute_spread_names: The names of the variables
                whose absolute spread is computed
                instead of their standardized dispersion,
                namely their standard deviation for the coefficient of variation
                and their interquartile range
                for the quartile coefficient of dispersion,
                e.g. a constraint margin `g = y - y_max`
                whose zero is a threshold rather than a physical zero,
                which makes its standardized dispersion meaningless.
                They must be among the uncertain variables
                and the variables of interest defined at instantiation,
                the ones that are not in `variable_names` being ignored.

        Returns:
            The component-wise absolute dispersions of the variables,
            which can be infinite,
            e.g. the coefficient of variation of a non-constant component
            whose mean is zero,
            or undefined (NaN),
            e.g. the coefficient of variation of a component equal to zero.

        Raises:
            ValueError: When `dispersion_measure` is neither the name
                of a standardized measure of dispersion nor a function,
                when a variable is
                neither an uncertain variable nor a variable of interest,
                when the multidisciplinary system has not been sampled,
                when `absolute_spread_names` is used
                with a function computing the dispersion
                or when this function returns an array
                whose size is not that of the variable.
        """
        if callable(dispersion_measure):
            compute_dispersion = dispersion_measure
        else:
            compute_dispersion = None
            compute_measure, compute_spread = _disp_meas_to_functions[
                self.__get_dispersion_measure(dispersion_measure)
            ]

        if variable_names is None:
            variable_names = self.__output_names

        known_names = (*self.__output_names, *self.__uncertain_names)
        variable_names = self.__check_names(
            variable_names, known_names, _variable_expectation
        )
        spread_names = set(
            self.__check_names(
                absolute_spread_names, known_names, _variable_expectation
            )
        )
        if spread_names and compute_dispersion is not None:
            msg = (
                "The absolute spread requires a standardized measure of dispersion, "
                "not a function computing the dispersion; "
                f"got absolute_spread_names={pretty_repr(spread_names)}."
            )
            raise ValueError(msg)

        # The dataset is read first to check that the system has been sampled.
        dataset = self.dataset
        if not variable_names:
            return {}

        name_to_dispersion = {}
        with errstate(divide="ignore", invalid="ignore"):
            if compute_dispersion is not None:
                for name in variable_names:
                    name_to_dispersion[name] = self.__apply_dispersion_function(
                        compute_dispersion, dataset, name
                    )
            else:
                for compute, names in (
                    (
                        compute_measure,
                        [n for n in variable_names if n not in spread_names],
                    ),
                    (
                        compute_spread,
                        [n for n in variable_names if n in spread_names],
                    ),
                ):
                    # EmpiricalStatistics uses all the variables when names is empty.
                    if names:
                        name_to_dispersion.update(
                            compute(EmpiricalStatistics(dataset, names))
                        )

        return {name: absolute(name_to_dispersion[name]) for name in variable_names}

    @staticmethod
    def __apply_dispersion_function(
        compute_dispersion: DispersionFunction, dataset: Dataset, name: str
    ) -> RealArray:
        """Compute the dispersion of a variable with a function.

        Args:
            compute_dispersion: The function computing the dispersion
                of a variable from its sample.
            dataset: The samples.
            name: The name of the variable.

        Returns:
            The component-wise dispersion of the variable.

        Raises:
            ValueError: When the function returns an array
                whose size is not that of the variable.
        """
        sample = dataset.get_view(variable_names=name).to_numpy()
        dispersion = asarray(compute_dispersion(sample))
        size = sample.shape[1]
        if dispersion.size != size:
            msg = (
                "The function computing the dispersion must return "
                f"an array of size {size} for the variable {name!r}; "
                f"got an array of shape {dispersion.shape}."
            )
            raise ValueError(msg)

        return dispersion.reshape(size)

    @classmethod
    def __get_dispersion_measure(cls, name: str) -> DispersionMeasure:
        """Return a standardized measure of dispersion from its name.

        Args:
            name: The name of the standardized measure of dispersion.

        Returns:
            The standardized measure of dispersion.

        Raises:
            ValueError: When the name is not that of
                a standardized measure of dispersion.
        """
        try:
            return cls.DispersionMeasure(name)
        except ValueError as error:
            names = pretty_repr([measure.value for measure in cls.DispersionMeasure])
            msg = (
                "The dispersion measure must be a function or one of "
                f"{names}; got {name!r}."
            )
            raise ValueError(msg) from error

    @staticmethod
    def __check_names(
        names: Iterable[str], known_names: Iterable[str], expectation: str
    ) -> list[str]:
        """Check that variables are known.

        Args:
            names: The names of the variables.
            known_names: The names of the known variables.
            expectation: The expectation on the variables,
                starting the error message.

        Returns:
            The names of the variables, without duplicates.

        Raises:
            ValueError: When a variable is unknown.
        """
        names = list(dict.fromkeys(names))
        unknown_names = set(names).difference(known_names)
        if unknown_names:
            msg = f"{expectation}; got unknown ones: {pretty_repr(unknown_names)}."
            raise ValueError(msg)

        return names

    def draw(
        self,
        maximum_thickness: float = 5.0,
        dispersion_measure: DispersionMeasure
        | str
        | DispersionFunction = DispersionMeasure.QCD,
        variable_names: Iterable[str] | None = None,
        show_degenerate_couplings: bool = True,
        degeneracy_threshold: float = 1e-6,
        edge_encoding: EdgeEncoding = EdgeEncoding.THICKNESS,
        color_map: str = "YlOrRd",
        color_map_range: tuple[float, float] = (0.35, 1.0),
        log_scale: bool = False,
        show_values: bool = False,
        title: str | None = None,
        absolute_spread_names: Iterable[str] = (),
        input_names: Iterable[str] = (),
        output_names: Iterable[str] = (),
    ) -> Digraph:
        """Draw the uncertain coupling graph.

        The graph is neither saved nor shown;
        use [save_graph()][gemseo.post.graph.save_graph]
        or its `render()` method to save it.

        Args:
            maximum_thickness: The maximum thickness of a line,
                given to the edge of the most dispersed coupling
                when the dispersion is encoded by the thickness.
                The edges of the other non-degenerate components
                are at least 0.1 thick, or `maximum_thickness` if smaller,
                so that they remain visible.
            dispersion_measure: A standardized measure of dispersion, or its name,
                e.g. `"CV"`,
                or a function computing the dispersion of a variable from its sample.
            variable_names: The names of the coupling variables of interest,
                among those defined at instantiation.
                If `None`,
                use all the coupling variables of interest defined at instantiation.
            show_degenerate_couplings: Whether to draw the components of the variables
                whose dispersion is zero or undefined,
                e.g. a constant component
                or, for the coefficient of variation,
                a component identically equal to zero,
                with thin gray dashed edges.
                Otherwise, leave them out,
                as well as the nodes of the input and output variables
                whose components are all degenerate.
            degeneracy_threshold: The standardized dispersion
                below which a component is considered as degenerate,
                e.g. the coefficient of variation of a constant component
                computed with round-off errors,
                or the coefficient of variation of a component
                computed by an MDA up to its tolerance.
                It does not apply to the absolute spreads
                nor to the dispersions computed by a function.
            edge_encoding: The encoding of the dispersion by the edges.
                The color reads better than the thickness
                when the dispersions span less than a decade.
            color_map: The name of the matplotlib colormap
                used when the dispersion is encoded by the color,
                from the least dispersed coupling to the most dispersed one.
                The default one goes from yellow to red,
                so that the most dispersed couplings are the darkest
                and stand out on a white background.
            color_map_range: The part of the colormap that is used,
                as the lower and upper bounds of an interval of $[0, 1]$,
                given to the least and most dispersed couplings.
                The default lower bound leaves out the lightest colors
                of the default colormap,
                which would make the least dispersed couplings vanish
                on a white background.
            log_scale: Whether to place the dispersions on the colormap
                with a logarithmic scale;
                only when the dispersion is encoded by the color.
            show_values: Whether to write the dispersion
                under the name of the coupling variable,
                as a percentage for a standardized measure of dispersion.
            title: The title of the graph.
                If `None`,
                use `"<measure> of the coupling variables"`,
                e.g. `"CV of the coupling variables"`,
                or `"<measure> of the variables"`
                when input or output variables are drawn.
                If empty, draw no title.
            absolute_spread_names: The names of the variables
                whose absolute spread is computed
                instead of their standardized dispersion,
                namely their standard deviation for the coefficient of variation
                and their interquartile range
                for the quartile coefficient of dispersion,
                e.g. a constraint margin `g = y - y_max`
                whose zero is a threshold rather than a physical zero,
                which makes its standardized dispersion meaningless.
                They must be among the uncertain variables
                and the variables of interest defined at instantiation,
                the ones that are not drawn being ignored.
                Their edges are dotted, with a constant thickness,
                labeled with the value of the absolute spread,
                and left out of the scale of the other variables.
            input_names: The names of the uncertain variables to draw
                as nodes above the disciplines,
                with an edge to each discipline that has them as inputs,
                e.g. `list(uncertain_space)`.
                These edges encode the dispersions of the uncertain variables
                on the same scale as the coupling variables.
            output_names: The names of the variables of interest to draw
                as nodes below the disciplines,
                with an edge from each discipline that computes them,
                e.g. the objective and the constraints of a design problem.
                These edges encode the dispersions of these variables
                on the same scale as the coupling variables.
                When not empty,
                the outputs of the disciplines without successors
                are no longer drawn as edges.

        Returns:
            The uncertain coupling graph,
            whose nodes are named as described in
            [draw_coupling_graph()][gemseo.post.graph.draw_coupling_graph].

        Raises:
            ValueError: When `dispersion_measure` is neither the name
                of a standardized measure of dispersion nor a function,
                when a variable of interest
                was not defined as such at instantiation,
                when an input variable is not an uncertain variable,
                when an output variable is not a variable of interest,
                when the multidisciplinary system has not been sampled,
                when `color_map_range` is not an interval of $[0, 1]$,
                when `log_scale` is `True`
                and the dispersion is not encoded by the color,
                when `absolute_spread_names` is used
                with a function computing the dispersion
                or when this function returns an array
                whose size is not that of the variable.

        Note:
            The dispersions are those of
            [compute_dispersions()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.compute_dispersions].
            The thickness of an edge is proportional to the absolute dispersion
            of its coupling,
            the most dispersed coupling being drawn with the maximum thickness;
            likewise,
            the most dispersed coupling is drawn
            with the color at the upper bound of `color_map_range`
            and the least dispersed one with the color at its lower bound,
            or at its upper bound when all the dispersions are equal.
            The value of the dispersion of a scalar input or output variable
            is written in the label of its node
            and that of a vector one in the labels of its edges,
            one per component.
            An infinite dispersion,
            e.g. the coefficient of variation of a non-constant component
            whose mean is zero,
            is drawn as the most dispersed coupling,
            while a zero, undefined or small dispersion
            (see `degeneracy_threshold`),
            e.g. the coefficient of variation of a component equal to zero,
            is drawn with a thin gray dashed edge
            or left out, see `show_degenerate_couplings`.
        """
        spread_names = set(absolute_spread_names)
        if log_scale and edge_encoding != self.EdgeEncoding.COLOR:
            msg = (
                "The logarithmic scale requires encoding the dispersion by the color; "
                f"got edge_encoding={edge_encoding}."
            )
            raise ValueError(msg)

        lower_color, upper_color = color_map_range
        if not 0.0 <= lower_color <= upper_color <= 1.0:
            msg = (
                "The range of the colormap must be an interval of [0, 1]; "
                f"got {color_map_range!r}."
            )
            raise ValueError(msg)

        if variable_names is None:
            variable_names = self.__output_names

        variable_names = set(
            self.__check_names(
                variable_names, self.__output_names, _variable_of_interest_expectation
            )
        )
        input_names = self.__check_names(
            input_names, self.__uncertain_names, _uncertain_variable_expectation
        )
        output_names = self.__check_names(
            output_names, self.__output_names, _output_variable_expectation
        )
        dependency_graph = DependencyGraph(self.__scenario.disciplines)
        edges = [
            (head_disc, tail_disc, variable_names.intersection(coupling_names))
            for head_disc, tail_disc, coupling_names in dependency_graph.graph.edges(
                data=dependency_graph.io
            )
        ]
        edges.extend(
            (
                discipline,
                discipline,
                variable_names.intersection(
                    discipline.io.input_grammar.names
                ).intersection(discipline.io.output_grammar.names),
            )
            for discipline in dependency_graph.graph.nodes
        )
        coupling_names = set().union(*(names for _, _, names in edges))
        # Only the coupling variables of interest
        # and the input and output variables are drawn.
        output_names_to_measures = self.compute_dispersions(
            dispersion_measure,
            sorted(coupling_names.union(input_names, output_names)),
            spread_names,
        )
        is_standardized = not callable(dispersion_measure)
        # A component is degenerate when its dispersion is zero or undefined,
        # or when its standardized dispersion is below the threshold.
        name_to_degeneracy = {}
        for name, measure in output_names_to_measures.items():
            is_degenerate = isnan(measure) | (measure == 0.0)
            if is_standardized and name not in spread_names:
                is_degenerate |= measure < degeneracy_threshold

            name_to_degeneracy[name] = is_degenerate

        if not show_degenerate_couplings:
            input_names = [
                name for name in input_names if not name_to_degeneracy[name].all()
            ]
            output_names = [
                name for name in output_names if not name_to_degeneracy[name].all()
            ]

        # The non-degenerate finite measures are mapped to levels in [0, 1],
        # the largest one to 1:
        # for the thickness, proportionally to the measure;
        # for the color, linearly or, with log_scale, logarithmically,
        # from the smallest one (0) to the largest one.
        # An infinite measure is mapped to 1, as any measure when they are all equal.
        positive_finite_measures = [
            value
            for name, measure in output_names_to_measures.items()
            if name not in spread_names
            for value in measure[isfinite(measure) & ~name_to_degeneracy[name]]
        ]
        largest_measure = max(positive_finite_measures, default=1.0)
        smallest_measure = min(positive_finite_measures, default=1.0)
        use_color = edge_encoding == self.EdgeEncoding.COLOR
        transform = log10 if log_scale else float
        if use_color:
            offset = transform(smallest_measure)
            scale = transform(largest_measure) - offset
            colormap = colormaps[color_map]
        else:
            offset = 0.0
            scale = largest_measure
            minimum_thickness = min(_minimum_edge_thickness, maximum_thickness)

        def get_encoding_attributes(value: float) -> dict[str, str]:
            """Return the attributes of an edge encoding a positive measure.

            Args:
                value: The positive measure.

            Returns:
                The attributes of the edge.
            """
            if isinf(value) or scale == 0.0:
                level = 1.0
            else:
                level = (transform(value) - offset) / scale

            if use_color:
                return {
                    "color": to_hex(
                        colormap(lower_color + (upper_color - lower_color) * level)
                    ),
                    "penwidth": _colored_edge_thickness,
                }

            thickness = max(round(level * maximum_thickness, 2), minimum_thickness)
            return {"penwidth": str(thickness)}

        def add_value(label: str, name: str, value: float, is_degenerate: bool) -> str:
            """Add the value of a dispersion to a label if it is to be shown.

            Args:
                label: The label.
                name: The name of the variable.
                value: The value of the dispersion.
                is_degenerate: Whether the dispersion is degenerate.

            Returns:
                The label followed by the value of the dispersion
                for an absolute spread
                or, if `show_values`, for a non-degenerate dispersion;
                the label alone otherwise.
            """
            is_spread = name in spread_names
            if is_degenerate or not (is_spread or show_values):
                return label

            value_format = ".1%" if is_standardized and not is_spread else ".3g"
            return f"{label}\\n{value:{value_format}}"

        def get_edges(
            tail: BaseDiscipline | None, head: BaseDiscipline | None, name: str
        ) -> list[dict[str, str]]:
            """Return the attributes of the edges of a variable.

            Args:
                tail: The tail discipline of the edges,
                    `None` for the node of an input variable.
                head: The head discipline of the edges,
                    `None` for the node of an output variable
                    or for the outputs of a leaf discipline.
                name: The name of the variable.

            Returns:
                The attributes of the edges, one edge per component,
                none for an output of a leaf discipline,
                a variable that is not drawn,
                e.g. an input or output variable between two disciplines
                that is not among the coupling variables of interest,
                or a degenerate component that is not shown.
            """
            is_leaf_output = head is None and not output_names
            is_variable_edge = tail is None or head is None
            if (
                is_leaf_output
                or name not in output_names_to_measures
                or (not is_variable_edge and name not in coupling_names)
            ):
                return []

            # The edges of a variable node are labeled only for a vector variable,
            # as the node is labeled with the name of the variable.
            measure = output_names_to_measures[name]
            is_degenerate = name_to_degeneracy[name]
            size = measure.size
            edges = []
            for i, value in enumerate(measure):
                if is_degenerate[i]:
                    if not show_degenerate_couplings:
                        continue

                    attributes = _degenerate_edge_attributes
                elif name in spread_names:
                    attributes = _absolute_spread_edge_attributes
                else:
                    attributes = get_encoding_attributes(value)

                if is_variable_edge and size == 1:
                    edges.append(attributes)
                else:
                    label = add_value(
                        repr_variable(name, i, size), name, value, is_degenerate[i]
                    )
                    edges.append({"label": label, **attributes})

            return edges

        def get_node_attributes(name: str, is_input: bool) -> dict[str, str]:
            """Return the attributes of the node of an input or output variable.

            Args:
                name: The name of the variable.
                is_input: Whether the variable is an input.

            Returns:
                The attributes of the node,
                labeled with the value of the dispersion of a scalar variable.
            """
            measure = output_names_to_measures[name]
            label = name
            if measure.size == 1:
                label = add_value(label, name, measure[0], name_to_degeneracy[name][0])

            node_attributes = (
                _input_node_attributes if is_input else _output_node_attributes
            )
            return {"label": label, **node_attributes}

        digraph = draw_coupling_graph(
            dependency_graph,
            get_edges=get_edges,
            input_names=input_names,
            output_names=output_names,
            get_node_attributes=get_node_attributes,
        )
        if title is None:
            measure_name = dispersion_measure if is_standardized else "Dispersion"
            kind = "" if input_names or output_names else "coupling "
            title = f"{measure_name} of the {kind}variables"

        if title:
            digraph.attr(label=title, labelloc="t")

        return digraph


_disp_meas_to_functions: Final[
    dict[
        UncertainCouplingGraph.DispersionMeasure,
        tuple[
            Callable[[EmpiricalStatistics], dict[str, RealArray]],
            Callable[[EmpiricalStatistics], dict[str, RealArray]],
        ],
    ]
] = {
    UncertainCouplingGraph.DispersionMeasure.CV: (
        EmpiricalStatistics.compute_variation_coefficient,
        EmpiricalStatistics.compute_standard_deviation,
    ),
    UncertainCouplingGraph.DispersionMeasure.QCD: (
        EmpiricalStatistics.compute_quartile_coefficient_of_dispersion,
        EmpiricalStatistics.compute_interquartile_range,
    ),
}
"""The functions computing the dispersion measures from empirical statistics.

For each measure,
the function computing the standardized dispersion
and the one computing the associated absolute spread.
"""

_variable_of_interest_expectation: Final[str] = (
    "The variables of interest must be among those defined at instantiation"
)
"""The expectation on the names of variables of interest."""

_uncertain_variable_expectation: Final[str] = (
    "The input variables must be among the uncertain variables"
)
"""The expectation on the names of input variables."""

_output_variable_expectation: Final[str] = (
    "The output variables must be among the variables of interest "
    "defined at instantiation"
)
"""The expectation on the names of output variables."""

_variable_expectation: Final[str] = (
    "The variables must be among the uncertain variables "
    "and the variables of interest defined at instantiation"
)
"""The expectation on the names of variables whose dispersions are computed."""

_input_node_attributes: Final[dict[str, str]] = {
    "fillcolor": "lightblue",
    "shape": "box",
}
"""The attributes of the node of an input variable.

The nodes are filled, in white by default, by
[draw_coupling_graph()][gemseo.post.graph.draw_coupling_graph].
"""

_output_node_attributes: Final[dict[str, str]] = {"shape": "box"}
"""The attributes of the node of an output variable."""

_absolute_spread_edge_attributes: Final[dict[str, str]] = {
    "penwidth": "1",
    "style": "dotted",
}
"""The attributes of the edge of a component whose absolute spread is drawn."""

_degenerate_edge_attributes: Final[dict[str, str]] = {
    "color": "gray",
    "penwidth": "1",
    "style": "dashed",
}
"""The attributes of the edge of a component with a zero or undefined dispersion."""

_colored_edge_thickness: Final[str] = "3"
"""The thickness of an edge whose color encodes the dispersion."""

_minimum_edge_thickness: Final[float] = 0.1
"""The minimum thickness of an edge whose thickness encodes a positive dispersion.

It prevents a small dispersion from being drawn with an invisible edge.
"""
