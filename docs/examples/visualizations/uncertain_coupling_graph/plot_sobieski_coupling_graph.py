# Copyright 2021 IRT Saint Exupéry, https://www.irt-saintexupery.com
#
# This work is licensed under a BSD 0-Clause License.
#
# Permission to use, copy, modify, and/or distribute this software
# for any purpose with or without fee is hereby granted.
#
# THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL
# WARRANTIES WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED
# WARRANTIES OF MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL
# THE AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT, INDIRECT,
# OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING
# FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT,
# NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION
# WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
"""# The uncertain coupling graph for the Sobieski's SSBJ use case."""

from __future__ import annotations

from gemseo.doe import OT_OPT_LHS_Settings
from gemseo.problem.mdo.sobieski import SobieskiAerodynamics
from gemseo.problem.mdo.sobieski import SobieskiMission
from gemseo.problem.mdo.sobieski import SobieskiProblem
from gemseo.problem.mdo.sobieski import SobieskiPropulsion
from gemseo.problem.mdo.sobieski import SobieskiStructure
from gemseo.space import DesignSpace
from gemseo.util.data_conversion import split_array_to_dict_of_arrays

from gemseo_umdo.visualization.uncertain_coupling_graph import ColorEncodingSettings
from gemseo_umdo.visualization.uncertain_coupling_graph import UncertainCouplingGraph

# %%
# First,
# we define an uncertain space around the optimum design:
design_space = SobieskiProblem().design_space
design_variable_names = ["x_1", "x_2", "x_3", "x_shared"]
design_space.filter(design_variable_names)
optimum_design = split_array_to_dict_of_arrays(
    SobieskiProblem().optimum_design,
    {n: v.size for n, v in design_space.variables.items()},
    design_variable_names,
)

uncertain_space = DesignSpace()
for name, value in optimum_design.items():
    uncertain_space.add_variable(
        name,
        size=value.size,
        lower_bound=value * 0.95,
        upper_bound=value * 1.05,
        value=value,
    )

# %%
# Then,
# we define the disciplines:
disciplines = [
    SobieskiAerodynamics(),
    SobieskiStructure(),
    SobieskiPropulsion(),
    SobieskiMission(),
]

# %%
# Thirdly,
# we instantiate an uncertain coupling graph:
uncertain_coupling_graph = UncertainCouplingGraph(disciplines, uncertain_space)

# %%
# and sample the multidisciplinary system with 100 evaluations:
uncertain_coupling_graph.sample(OT_OPT_LHS_Settings(n_samples=100))

# %%
# Lastly,
# we draw it:
uncertain_coupling_graph.draw()

# %%
# The graph is a
# [graphviz.Digraph](https://graphviz.readthedocs.io/en/stable/api.html#graphviz.Digraph)
# displayed in a web page or a Jupyter notebook.
# Use [save_graph()][gemseo.post.graph.save_graph]
# to save it on the disk,
# e.g. `save_graph(uncertain_coupling_graph.draw(), "graph.pdf")`.

# %%
# The dispersions of a few percent are hard to rank by eye from the thicknesses;
# we can encode them by the color of the edges
# and write their values in the labels:
uncertain_coupling_graph.draw(edge_encoding=ColorEncodingSettings(), show_values=True)

# %%
# We can also draw where the uncertainty enters the process,
# here the uncertain variables `x_2` and `x_3` above the disciplines,
# and which outputs of interest it reaches,
# here the range `y_4` below the disciplines:
uncertain_coupling_graph.draw(
    edge_encoding=ColorEncodingSettings(),
    show_values=True,
    input_names=["x_2", "x_3"],
    output_names=["y_4"],
)

# %%
# The values of the dispersions are also available:
uncertain_coupling_graph.compute_dispersions()
