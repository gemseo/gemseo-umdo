<!--
 Copyright 2021 IRT Saint Exupéry, https://www.irt-saintexupery.com

 This work is licensed under the Creative Commons Attribution-ShareAlike 4.0
 International License. To view a copy of this license, visit
 http://creativecommons.org/licenses/by-sa/4.0/ or send a letter to Creative
 Commons, PO Box 1866, Mountain View, CA 94042, USA.
-->

# Uncertain coupling graph

## Introduction

Standard sensitivity analysis[@saltelli2008global;@iooss2015review]
seeks to identify the uncertain inputs that have an impact on a model output.
Similarly,
in the case of a multidisciplinary system,
some uncertain inputs can have a more significant impact
on certain disciplines.

### Graph

Then,
the goal of the
[UncertainCouplingGraph][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph]
proposed by GEMSEO-UMDO
is to identify:

- the coupling variables that are not impacted by the uncertain inputs,
- the disciplines that are not impacted by the uncertain inputs.

The nodes of this graph represent the disciplines
while the edges represent the coupling variables.

The thickness of an edge is proportional
to the absolute value of the dispersion of the corresponding coupling variable.
This thickness is relative to the most dispersed coupling variable drawn,
whose edge has the maximum thickness.
Consequently,
a graph restricted to some coupling variables
is not comparable with the graph of all the coupling variables.

A node connected only by ultra-thin edges
will therefore be judged to be very insensitive
to uncertain inputs.

A coupling variable with a zero or undefined dispersion,
e.g. a constant coupling variable,
is drawn with a gray dashed edge of minimum thickness.

### Dispersion measures

The dispersion of a coupling variable is computed using a
[DispersionMeasure][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.DispersionMeasure].
GEMSEO-UMDO proposes two dispersion measures.

The
[coefficient of variation](https://en.wikipedia.org/wiki/Coefficient_of_variation)
(COV) represents
the standard deviation normalized by the mean value:

$$\textrm{COV}[Y]=\frac{\mathbb{S}[Y]}{\mathbb{E}[Y]}$$

where $\mathbb{E}[Y]$ and $\mathbb{S}[Y]$
are the expectation and standard deviation
of the random variable $Y$.
$\textrm{COV}[Y]$ tends to infinity as $\textrm{E}[Y]$ tends to 0,
which makes it sensitive to small changes in $\textrm{E}[Y]$
for values near zero.

The
[quartile coefficient of dispersion](https://en.wikipedia.org/wiki/Quartile_coefficient_of_dispersion)
(QCD)
represents the
[interquartile range](https://en.wikipedia.org/wiki/Interquartile_range)
(IQR)
normalized by the sum of the first and third quartile:

$$\textrm{QCD}[Y]=\frac{\mathbb{q}_{75\%}[Y]-\mathbb{q}_{25\%}[Y]}{\mathbb{q}_{25\%}[Y]+\mathbb{q}_{75\%}[Y]}$$

where $\mathbb{q}_{\alpha}[Y]$ is the $\alpha$-quantile of $Y$.

## API

Firstly,
the [UncertainCouplingGraph][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph]
is built from
a collection of disciplines,
an uncertain space
and possibly a subset of coupling variable names.

``` py
graph = UncertainCouplingGraph(disciplines, uncertain_space)
```

Then,
the disciplines are sampled
using an [optimized Latin hypercube sampling technique][gemseo.doe.openturns.settings.ot_opt_lhs.OT_OPT_LHS_Settings]:

``` py
graph.sample(OT_OPT_LHS_Settings(n_samples=100))
```

!!! warning
    Passing the settings of the DOE algorithm is mandatory.
    In the previous example, we used 100 samples.

Lastly,
the method
[draw()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.draw]
draws the graph as a
[graphviz.Digraph](https://graphviz.readthedocs.io/en/stable/api.html#graphviz.Digraph),
displayed in a Jupyter notebook
and saved on the disk with
[save_graph()][gemseo.post.graph.save_graph],
the extension of the file setting the format:

``` py
from gemseo.post.graph import save_graph

digraph = graph.draw()
save_graph(digraph, "uncertain_coupling_graph.png")
```

The `render()` method of the graph can also save it
and display it in a window,
e.g. `digraph.render(outfile="uncertain_coupling_graph.png", view=True)`.

![Uncertain coupling graph](../../images/uncertain_coupling_graph.png)

*Uncertainty coupling graph from the Sobieski's SSBJ problem.*

!!! note
    Several examples of uncertain coupling graphs,
    including this one,
    can be found in a [dedicated gallery](../../generated/examples/visualizations/index.md).

### Options

At the sampling stage,
the DOE algorithm and its options can be modified
by passing other DOE settings,
e.g. `OT_MONTE_CARLO_Settings(n_samples=100)`,
to the method
[sample()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.sample].

At the drawing stage,
the argument `dispersion_measure`
allows to change the dispersion measure (QCD by default),
e.g. `"CV"`,
or to pass a function computing the dispersion of a variable
from its sample shaped as `(n_samples, size)`,
e.g. `lambda x: x.std(0)`.
The title of the graph names the dispersion measure;
the argument `title` changes it
and an empty string removes it.

It is also possible to filter some coupling variables
with the argument `coupling_names` (all coupling variables are displayed by default).

The maximum edge thickness (5 by default)
and the minimum one (0.1 by default),
which is also that of the degenerate couplings,
can be set with
`edge_encoding=ThicknessEncodingSettings(maximum_thickness=..., minimum_thickness=...)`,
see [ThicknessEncodingSettings][gemseo_umdo.visualization.uncertain_coupling_graph.ThicknessEncodingSettings].
The settings of the edge encodings are imported from the module of the graph:

``` py
from gemseo_umdo.visualization.uncertain_coupling_graph import ColorEncodingSettings
from gemseo_umdo.visualization.uncertain_coupling_graph import ThicknessEncodingSettings
```

The following figures illustrate these options
on a toy problem with three disciplines `D1`, `D2` and `D3`
and two Gaussian uncertain variables
$u_1\sim\mathcal{N}(1,0.05^2)$ and $u_2\sim\mathcal{N}(1,0.03^2)$,
sampled 200 times
and drawn with the CV:

- $y_1=u_1$, $y_4=\sqrt{u_2}$ and $y_5=y_1u_2$,
  whose CVs are between 1.5 % and 6 %,
- $y_2=2$, which is constant,
- $y_3=0$, which is identically zero,
- $g=y_1+y_4-1.95$, a margin whose zero is a threshold.

![Uncertain coupling graph with the thickness encoding](../../images/uncertain_coupling_graph_thickness.png)

*`graph.draw(dispersion_measure="CV")`:
the constant coupling $y_2$ and the zero coupling $y_3$
are drawn with gray dashed edges,
and the large CV of the margin $g$ (about 105 %)
makes the other edges thin.*

When the dispersions span less than a decade,
the thicknesses are hard to rank by eye
and the color reads better:
`edge_encoding` set to
[ColorEncodingSettings][gemseo_umdo.visualization.uncertain_coupling_graph.ColorEncodingSettings]
draws edges of constant thickness (`thickness`, 3 by default)
whose color is given by the dispersion on the matplotlib colormap `color_map`,
with a logarithmic scale if `log_scale` is `True`.
The default colormap `"YlOrRd"` goes from yellow to red,
so that the most dispersed couplings are the darkest
and stand out on the white background;
the field `color_map_range` sets the part of the colormap that is used,
$[0.35, 1]$ by default,
which leaves out its lightest colors
on which the least dispersed couplings would vanish.
The argument `show_values` writes the dispersions
under the names of the coupling variables,
so that the graph can be read without a legend.

![Uncertain coupling graph with the color encoding](../../images/uncertain_coupling_graph_color.png)

*`graph.draw(dispersion_measure="CV", edge_encoding=ColorEncodingSettings(), show_values=True)`:
the CVs are written in the labels,
but the margin $g$ still stretches the color scale.*

The coupling variables with a zero or undefined dispersion
can be left out with `show_degenerate_couplings=False`.
A standardized dispersion below `degeneracy_threshold` ($10^{-6}$ by default)
is also considered as zero,
e.g. the CV of a constant output computed with round-off errors
or that of an output computed by an MDA up to its tolerance:
otherwise,
it would be drawn as a real coupling
and would stretch the logarithmic color scale.

The CV and the QCD are relative,
so they are meaningless for a quantity whose zero is a threshold
rather than a physical zero,
e.g. a constraint margin $g=y-y_{\max}$:
its standardized dispersion depends on an arbitrary origin
and can stretch the scale of the other variables.
The argument `absolute_spread_names` lists such variables,
whose absolute spread is drawn instead,
namely the standard deviation for the CV
and the interquartile range for the QCD;
their edges are dotted,
labeled with the value of the absolute spread
and left out of the scale of the other variables.

![Uncertain coupling graph with an absolute spread](../../images/uncertain_coupling_graph_absolute_spread.png)

*`graph.draw(dispersion_measure="CV", edge_encoding=ColorEncodingSettings(), show_values=True, absolute_spread_names=["g"])`:
the margin $g$ is drawn dotted with its standard deviation,
so that the CVs between 1.5 % and 6 % span the colormap.*

The coupling graph shows how the uncertainty propagates between the disciplines.
To also show where it enters the process
and which outputs of interest it reaches,
the argument `input_names` draws uncertain variables
as nodes above the disciplines,
with an edge to each discipline that has them as inputs,
and the argument `output_names` draws variables of interest,
e.g. the objective and the constraints of a design problem,
as nodes below the disciplines,
with an edge from each discipline that computes them.
These edges encode the dispersions of these variables
on the same scale as the coupling variables,
and the dispersion of a scalar variable is written in its node
when `show_values` is `True`.

![Uncertain coupling graph with input and output variables](../../images/uncertain_coupling_graph_inputs_outputs.png)

*`graph.draw(dispersion_measure="CV", edge_encoding=ColorEncodingSettings(), show_values=True, absolute_spread_names=["g"], input_names=["u1", "u2"], output_names=["g", "z"])`:
the uncertain variables $u_1$ and $u_2$ enter `D1` and `D2`
and the output $z$ is computed by `D3`.*

### Values

The method
[compute_dispersions()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.compute_dispersions]
returns the dispersions, made non-negative,
of variables of interest or uncertain variables,
as encoded by
[draw()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.draw],
for a report, a table or a test:

``` py
dispersions = graph.compute_dispersions("CV")
```

The method
[to_dataset()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.to_dataset]
returns the samples of the uncertain variables and of the variables of interest,
gathered from all the calls to
[sample()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.sample],
to estimate other statistics without sampling again.
