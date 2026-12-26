<!--
Copyright 2021 IRT Saint Exupéry, https://www.irt-saintexupery.com

This work is licensed under the Creative Commons Attribution-ShareAlike 4.0
International License. To view a copy of this license, visit
http://creativecommons.org/licenses/by-sa/4.0/ or send a letter to Creative
Commons, PO Box 1866, Mountain View, CA 94042, USA.
-->

<!--
Changelog titles are:
- Added: for new features.
- Changed: for changes in existing functionality.
- Deprecated: for soon-to-be removed features.
- Removed: for now removed features.
- Fixed: for any bug fixes.
- Security: in case of vulnerabilities.
-->

# Changelog

All notable changes of this project will be documented here.

The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.0.0)
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Develop

### Added

- [UEvaluationScenario][gemseo_umdo.scenario.evaluation.UEvaluationScenario]
  evaluates statistics of outputs over the design space with a DOE algorithm;
  it is the counterpart of
  [EvaluationScenario][gemseo.scenario.evaluation.EvaluationScenario]
  for design under uncertainty:
  the statistics are added as observables with
  [add_observable()][gemseo_umdo.scenario.base.BaseUScenario.add_observable].
- The design strength [Rd][gemseo_umdo.problem.beam_model.core.variable.Rd]
  and the yield strength [Ry][gemseo_umdo.problem.beam_model.core.variable.Ry]
  of [AdvancedBeamRandomSpace][gemseo_umdo.problem.beam_model.advanced_random_space.AdvancedBeamRandomSpace]
  are available in
  [gemseo_umdo.problem.beam_model.core.variable][gemseo_umdo.problem.beam_model.core.variable].
- [Sampling.doe_algo][gemseo_umdo.formulation.sampling.Sampling.doe_algo]
  is the DOE library used to sample the disciplines.
- The U-MDO formulations
  [Sampling][gemseo_umdo.formulation.sampling.Sampling],
  [SequentialSampling][gemseo_umdo.formulation.sequential_sampling.SequentialSampling]
  and [Surrogate][gemseo_umdo.formulation.surrogate.Surrogate]
  support the quantile,
  e.g. `scenario.add_constraint("c", Quantile_Settings(level=0.95))`,
  with analytical derivatives for the first two;
  the fields of
  [Quantile_Settings][gemseo_umdo.statistic.settings.quantile.Quantile_Settings]
  are the `level` (default: 0.95)
  and the `method` of `numpy.quantile` (default: `"linear"`);
  the `level` is replaced by `max(level, 1 - level)`
  for an objective to minimize or a negativity inequality constraint
  and by `min(level, 1 - level)`
  for an objective to maximize or a positivity inequality constraint,
  so that the quantile is conservative;
  for an observable or an equality constraint, it is used as is;
  the name of the statistic always includes the level,
  e.g. `"Q[y; 0.95]"`.
  For [Sampling][gemseo_umdo.formulation.sampling.Sampling]
  and [SequentialSampling][gemseo_umdo.formulation.sequential_sampling.SequentialSampling],
  this statistic cannot be estimated iteratively:
  using it requires `estimate_statistics_iteratively=False`,
  otherwise a `ValueError` is raised.
- [BaseUMDOFormulation.estimate_statistic_jacobians][gemseo_umdo.formulation.core.base.BaseUMDOFormulation.estimate_statistic_jacobians]
  is whether to sample a design point once to estimate both the statistics
  and their Jacobians;
  the U-scenarios set it from their driver
  and the differentiation method of their problem,
  and reset it at the end of each execution with
  [BaseUMDOFormulation.reset_execution_state()][gemseo_umdo.formulation.core.base.BaseUMDOFormulation.reset_execution_state].
- The statistics of the U-scenarios and U-MDO formulations are set by Pydantic models:
  [Mean_Settings][gemseo_umdo.statistic.settings.mean.Mean_Settings],
  [Variance_Settings][gemseo_umdo.statistic.settings.variance.Variance_Settings],
  [StandardDeviation_Settings][gemseo_umdo.statistic.settings.standard_deviation.StandardDeviation_Settings],
  [Margin_Settings][gemseo_umdo.statistic.settings.margin.Margin_Settings],
  [Probability_Settings][gemseo_umdo.statistic.settings.probability.Probability_Settings]
  and [Quantile_Settings][gemseo_umdo.statistic.settings.quantile.Quantile_Settings],
  e.g. `scenario.add_constraint("c", Margin_Settings(factor=3.0))`;
  the name of a statistic, e.g. `"Mean"`, can be used for its default settings.
  A user can add a statistic `Foo`
  by deriving `Foo_Settings` from
  [BaseStatisticSettings][gemseo_umdo.statistic.settings.core.base.BaseStatisticSettings]
  and implementing an estimator `Foo` for each statistic estimation technique
  supporting it,
  deriving from the base estimator of this technique,
  e.g. [BaseSamplingEstimator][gemseo_umdo.formulation.estimator.sampling.base.BaseSamplingEstimator]
  for [Sampling][gemseo_umdo.formulation.sampling.Sampling];
  the estimators are in the package
  [gemseo_umdo.formulation.estimator][gemseo_umdo.formulation.estimator].
- The settings of the U-MDO formulations can be imported from
  [gemseo_umdo.formulation][gemseo_umdo.formulation],
  e.g. `from gemseo_umdo.formulation import Sampling_Settings`,
  the settings of the statistics from [gemseo_umdo.statistic][gemseo_umdo.statistic],
  e.g. `from gemseo_umdo.statistic import Margin_Settings`,
  and the U-scenarios from [gemseo_umdo.scenario][gemseo_umdo.scenario],
  e.g. `from gemseo_umdo.scenario import UMDOScenario`.
- [UncertainCouplingGraph.compute_dispersions()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.compute_dispersions]
  returns the component-wise dispersions, made non-negative,
  of the variables of interest and of the uncertain variables,
  as encoded by
  [draw()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.draw],
  e.g. for a report or a table,
  and [UncertainCouplingGraph.to_dataset()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.to_dataset]
  the samples of the uncertain variables and of the variables of interest,
  e.g. to estimate other statistics without sampling again.
- The argument `dispersion_measure` of
  [UncertainCouplingGraph.draw()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.draw]
  can be a
  [DispersionFunction][gemseo_umdo.visualization.uncertain_coupling_graph.DispersionFunction],
  computing the dispersion of a variable from its sample.
- [UncertainCouplingGraph.draw()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.draw]
  can encode the dispersion by the color of the edges
  instead of their thickness,
  which reads better when the dispersions span less than a decade,
  with its argument `edge_encoding` set to
  [ColorEncodingSettings][gemseo_umdo.visualization.uncertain_coupling_graph.ColorEncodingSettings],
  on the part `color_map_range` (default: `(0.35, 1.0)`)
  of the matplotlib colormap `color_map` (default: `"YlOrRd"`),
  from the least to the most dispersed coupling,
  with edges of thickness `thickness` (default: 3),
  and with a logarithmic scale if `log_scale` is `True`;
  it writes the dispersions under the names of the coupling variables
  if `show_values` is `True`;
  its argument `title` sets the title of the graph,
  an empty string drawing none.
- The argument `absolute_spread_names` of
  [UncertainCouplingGraph.compute_dispersions()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.compute_dispersions]
  and
  [UncertainCouplingGraph.draw()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.draw]
  lists the variables whose absolute spread is used
  instead of their standardized dispersion,
  namely the standard deviation instead of the coefficient of variation
  and the interquartile range instead of the quartile coefficient of dispersion,
  e.g. for a constraint margin whose zero is a threshold;
  [draw()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.draw]
  draws their edges dotted, labeled with their absolute spread
  and off the scale of the other variables.
- The arguments `input_names` and `output_names` of
  [UncertainCouplingGraph.draw()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.draw]
  draw uncertain variables as nodes above the disciplines
  and variables of interest,
  e.g. the objective and the constraints of a design problem,
  as nodes below the disciplines,
  with edges encoding their dispersions on the same scale as the coupling variables;
  [UncertainCouplingGraph.compute_dispersions()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.compute_dispersions]
  computes the dispersions of uncertain variables too.
- The argument `show_degenerate_couplings` (default: `True`) of
  [UncertainCouplingGraph.draw()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.draw]
  is whether to draw the components whose dispersion is zero or undefined
  with gray dashed edges, at most as thick as the other ones,
  or to leave them out,
  and its argument `degeneracy_threshold` (default: `1e-6`)
  is the standardized dispersion below which a component is considered as such,
  e.g. a constant component computed with round-off errors.

### Changed

- BREAKING CHANGE:
  the argument `create_training_dataset` of
  [ControlVariate.compute_samples()][gemseo_umdo.formulation.control_variate.ControlVariate.compute_samples]
  is renamed to `use_regressor_doe` and is keyword-only;
  use `compute_samples(problem, use_regressor_doe=True)`
  instead of `compute_samples(problem, True)`.
- BREAKING CHANGE:
  the argument `maximum_thickness` of
  [UncertainCouplingGraph.draw()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.draw]
  moved to
  [ThicknessEncodingSettings][gemseo_umdo.visualization.uncertain_coupling_graph.ThicknessEncodingSettings],
  the default value of its argument `edge_encoding`,
  and accepts a positive float;
  use `draw(edge_encoding=ThicknessEncodingSettings(maximum_thickness=10.0))`
  instead of `draw(maximum_thickness=10)`.
- BREAKING CHANGE:
  [SobolGraph][gemseo_umdo.visualization.sobol_graph.SobolGraph]
  is no longer a graph but holds the Sobol' indices,
  as GEMSEO removed `GraphView`;
  its new method
  [draw()][gemseo_umdo.visualization.sobol_graph.SobolGraph.draw]
  returns the graph as a
  [graphviz.Digraph](https://graphviz.readthedocs.io/en/stable/api.html#graphviz.Digraph),
  displayed in a Jupyter notebook
  and saved with
  [save_graph()][gemseo.post.graph.save_graph]
  or its `render()` method,
  e.g. `save_graph(SobolGraph.from_analysis(analysis, "y").draw(), "graph.pdf")`.
  The arguments `threshold` and `maximum_thickness`
  moved from the constructor to
  [draw()][gemseo_umdo.visualization.sobol_graph.SobolGraph.draw]
  and the attribute `threshold` was removed.
  The nodes are named `"v<i>"` for the variable at position `i`
  instead of their labels.
- BREAKING CHANGE:
  `UncertainCouplingGraph.visualize()` was replaced by
  [UncertainCouplingGraph.draw()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.draw],
  which returns a
  [graphviz.Digraph](https://graphviz.readthedocs.io/en/stable/api.html#graphviz.Digraph)
  drawn by [draw_coupling_graph()][gemseo.post.graph.draw_coupling_graph]
  instead of a `GraphView`,
  and neither saves nor shows it:
  the arguments `show`, `save`, `file_path` and `clean_up` were removed;
  save the graph with
  [save_graph()][gemseo.post.graph.save_graph]
  or its `render()` method,
  e.g. `save_graph(graph.draw(), "graph.pdf")`.
  The nodes are named `"d<i>"` for the discipline at position `i`,
  as described in [draw_coupling_graph()][gemseo.post.graph.draw_coupling_graph],
  and the edges show the tooltips of the coupling variables.
- [UncertainCouplingGraph.draw()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.draw]
  draws a title naming the dispersion measure by default,
  e.g. `"CV of the coupling variables"`,
  or `"CV of the variables"` when input or output variables are drawn;
  pass `title=""` to draw none.
- [AdvancedBeamRandomSpace][gemseo_umdo.problem.beam_model.advanced_random_space.AdvancedBeamRandomSpace]
  raises a `ValueError`
  when a name in `nominal_values` or in the dispersions is not an uncertain variable,
  when a dispersion is not positive,
  or when the lower bound $\mu-\delta$ of `b`, `h`, `t`, `L`, `E`, `Rd` or `Ry`
  is not positive.
- GEMSEO-UMDO requires GEMSEO 7.
- BREAKING CHANGE: the packages and modules are named in the singular, as in GEMSEO 7,
  except when named after a class whose name is plural,
  e.g. `gemseo_umdo.problem.truss.bars` defining `Bars`:
    - `gemseo_umdo.disciplines` → [gemseo_umdo.discipline][gemseo_umdo.discipline],
      whose noising disciplines moved to [gemseo_umdo.discipline.noiser][gemseo_umdo.discipline.noiser];
    - `gemseo_umdo.disciplines.utils`
      → [gemseo_umdo.discipline.noiser.util][gemseo_umdo.discipline.noiser.util];
    - `gemseo_umdo.disciplines.base_noiser`
      → [gemseo_umdo.discipline.noiser.base][gemseo_umdo.discipline.noiser.base];
    - `gemseo_umdo.disciplines.additive_noiser`
      → [gemseo_umdo.discipline.noiser.additive][gemseo_umdo.discipline.noiser.additive];
    - `gemseo_umdo.disciplines.multiplicative_noiser`
      → [gemseo_umdo.discipline.noiser.multiplicative][gemseo_umdo.discipline.noiser.multiplicative];
    - `gemseo_umdo.disciplines.noiser_factory`
      → [gemseo_umdo.discipline.noiser.factory][gemseo_umdo.discipline.noiser.factory],
      following the naming rule of the factories;
    - `gemseo_umdo.formulations` → [gemseo_umdo.formulation][gemseo_umdo.formulation],
      whose factory `UMDOFormulationsFactory` is renamed
      [UMDOFormulationFactory][gemseo_umdo.formulation.factory.UMDOFormulationFactory]
      and whose base classes move to the subpackage
      [core][gemseo_umdo.formulation.core], as in GEMSEO:
        - `base_umdo_formulation` → [core.base][gemseo_umdo.formulation.core.base],
        - `base_umdo_formulation_settings` → [core.base_settings][gemseo_umdo.formulation.core.base_settings],
        - `base_sampling_settings` → [core.base_sampling_settings][gemseo_umdo.formulation.core.base_sampling_settings],
        - `base_surrogate_settings` → [core.base_surrogate_settings][gemseo_umdo.formulation.core.base_surrogate_settings];
    - `gemseo_umdo.problems` → [gemseo_umdo.problem][gemseo_umdo.problem];
    - `gemseo_umdo.scenarios` → [gemseo_umdo.scenario][gemseo_umdo.scenario],
      whose modules are shortened as in GEMSEO:
        - `base_u_scenario` → [base][gemseo_umdo.scenario.base],
        - `umdo_scenario` → [mdo][gemseo_umdo.scenario.mdo];
    - `gemseo_umdo.statistics` → [gemseo_umdo.statistic][gemseo_umdo.statistic];
    - `gemseo_umdo.statistics.multilevel.base_pilot`
      → [gemseo_umdo.statistic.multilevel.base][gemseo_umdo.statistic.multilevel.base];
    - `gemseo_umdo.statistics.multilevel.mlmc.pilots`
      → [gemseo_umdo.statistic.multilevel.mlmc.pilot][gemseo_umdo.statistic.multilevel.mlmc.pilot],
      whose module `base_mlmc_pilot` is renamed
      [base][gemseo_umdo.statistic.multilevel.mlmc.pilot.base];
    - `gemseo_umdo.statistics.multilevel.mlmc_mlcv.pilots`
      → [gemseo_umdo.statistic.multilevel.mlmc_mlcv.pilot][gemseo_umdo.statistic.multilevel.mlmc_mlcv.pilot],
      whose module `base_mlmc_mlcv_pilot` is renamed
      [base][gemseo_umdo.statistic.multilevel.mlmc_mlcv.pilot.base];
    - `gemseo_umdo.use_cases` → [gemseo_umdo.problem][gemseo_umdo.problem],
      merged with the problems as in GEMSEO;
    - `gemseo_umdo.use_cases.beam_model.core.variables`
      → [gemseo_umdo.problem.beam_model.core.variable][gemseo_umdo.problem.beam_model.core.variable];
    - `gemseo_umdo.use_cases.{beam_model,heat_equation,spring_mass_model,truss}.uncertain_space`
      → `gemseo_umdo.problem.{beam_model,heat_equation,spring_mass_model,truss}.random_space`
      and `gemseo_umdo.use_cases.beam_model.advanced_uncertain_space`
      → [gemseo_umdo.problem.beam_model.advanced_random_space][gemseo_umdo.problem.beam_model.advanced_random_space],
      whose classes are renamed as the GEMSEO class they derive from, i.e.
      [RandomSpace][gemseo.space.random.RandomSpace]:
      `AdvancedBeamUncertainSpace` → [AdvancedBeamRandomSpace][gemseo_umdo.problem.beam_model.advanced_random_space.AdvancedBeamRandomSpace],
      `BeamUncertainSpace` → [BeamRandomSpace][gemseo_umdo.problem.beam_model.random_space.BeamRandomSpace],
      `HeatEquationUncertainSpace` → [HeatEquationRandomSpace][gemseo_umdo.problem.heat_equation.random_space.HeatEquationRandomSpace],
      `SpringMassUncertainSpace` → [SpringMassRandomSpace][gemseo_umdo.problem.spring_mass_model.random_space.SpringMassRandomSpace]
      and `TrussUncertainSpace` → [TrussRandomSpace][gemseo_umdo.problem.truss.random_space.TrussRandomSpace];
    - `gemseo_umdo.visualizations` → [gemseo_umdo.visualization][gemseo_umdo.visualization].
  The objects pickled with a previous version cannot be loaded,
  as their classes are stored with the old module paths.
  The loggers are named after the new module paths.
- BREAKING CHANGE:
  using a statistic that a U-MDO formulation does not support
  raises a `ValueError` listing the available statistics
  instead of an `ImportError`.
- BREAKING CHANGE:
  [UMDOScenario][gemseo_umdo.scenario.mdo.UMDOScenario]
  and [UOptAsUMDOScenario][gemseo_umdo.problem.uopt_as_umdo_scenario.UOptAsUMDOScenario]
  follow the API of the GEMSEO 7 scenarios:
    - they are instantiated from the disciplines (or the discipline),
      the design space, the uncertain space and the statistic estimation settings,
      e.g. `UMDOScenario(disciplines, design_space, uncertain_space, Sampling_Settings())`;
    - the objective is set after instantiation with
      [add_objective()][gemseo_umdo.scenario.mdo.UMDOScenario.add_objective],
      e.g. `scenario.add_objective("f", "Mean")`,
      and maximized with `minimize=False`;
      the arguments `objective_name`, `objective_statistic_name`,
      `objective_statistic_parameters` and `maximize_objective` are removed;
    - the MDO formulation is defined by the argument `formulation_settings`,
      a Pydantic model of settings
      (default: [MDF_Settings][gemseo.formulation.mdf_settings.MDF_Settings]);
      the arguments `formulation_name`, `formulation_settings_model`
      and `**formulation_settings` are removed.
- BREAKING CHANGE: the U-MDO formulations follow the API of the GEMSEO 7 formulations:
  they are instantiated from an optimization problem defined over the design space,
  the disciplines, the settings,
  the uncertain space and the settings of the MDO formulation,
  and create the objective with
  [create_objective()][gemseo_umdo.formulation.core.base.BaseUMDOFormulation.create_objective].
  Their MDO formulations evaluate the functions over the uncertain space
  with an [EvaluationProblem][gemseo.core.problem.evaluation.EvaluationProblem]
  whose observables include the output of the objective.
  The settings of the U-MDO formulations derive from
  [BaseFormulationSettings][gemseo.formulation.core.base_settings.BaseFormulationSettings].
- BREAKING CHANGE:
  [UncertainCouplingGraph.sample()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.sample]
  takes the settings of the DOE algorithm,
  e.g. `OT_OPT_LHS_Settings(n_samples=100)`,
  instead of `n_samples`, `algo_name` and `**algo_options`.
- [PCE_Settings][gemseo_umdo.formulation.pce_settings.PCE_Settings]
  raises a `ValueError` when `regressor_settings.learn_jacobian_data` is `True`
  and `approximate_statistics_jacobians` is `False`;
  this combination used to estimate the Jacobian of the statistics
  from the derivatives with respect to the uncertain variables
  instead of the design variables.
- BREAKING CHANGE: the `factor` of
  [Margin_Settings][gemseo_umdo.statistic.settings.margin.Margin_Settings]
  (default: 2) is replaced by its absolute value
  for an objective to minimize or a negativity inequality constraint
  and by the opposite of its absolute value
  for an objective to maximize or a positivity inequality constraint,
  so that the margin is conservative;
  for an observable or an equality constraint, it is used as is,
  whereas it used to be replaced by its absolute value for an equality constraint,
  and by the opposite of its absolute value when `positive=True`.
  The name of the statistic always includes the factor,
  e.g. `"Margin[o; 2.0]"` for `add_observable("o", "Margin")`,
  which used to be named `"Margin[o]"`.
- BREAKING CHANGE:
  the methods `add_objective()`, `add_constraint()` and `add_observable()`
  of [UMDOScenario][gemseo_umdo.scenario.mdo.UMDOScenario]
  and [UEvaluationScenario][gemseo_umdo.scenario.evaluation.UEvaluationScenario],
  and the methods `create_objective()`, `create_constraint()`, `add_constraint()`
  and `add_observable()` of the U-MDO formulations,
  take the settings of the statistic, or its name for its default settings,
  instead of the name of the statistic and its parameters as keyword arguments,
  e.g. `scenario.add_objective("f", Margin_Settings(factor=3.0))`
  instead of `scenario.add_objective("f", "Margin", factor=3.0)`;
  the argument `statistic_name` is renamed to `statistic_settings`.
  An integer `factor` is converted to a float,
  e.g. `"Margin[f; 3.0]"` instead of `"Margin[f; 3]"` for `factor=3`.
  The name of a probability always includes the threshold,
  e.g. `"P[f >= 0.0]"` for `add_observable("f", "Probability")`,
  which used to be named `"P[f >= ]"`.
- BREAKING CHANGE:
  the argument `output_name` of the method `add_constraint()`
  of [UMDOScenario][gemseo_umdo.scenario.mdo.UMDOScenario]
  and of the U-MDO formulations is renamed to `output_names`,
  as in GEMSEO.
- BREAKING CHANGE: the ALL_CAPS class attributes and module-level constants
  are named in lower snake case, as in GEMSEO 7:
    - `BaseNoiser.SHORT_NAME` → [short_name][gemseo_umdo.discipline.noiser.base.BaseNoiser.short_name];
    - `gemseo_umdo.formulations.factory.UMDO_FORMULATION_FACTORY`
      → [umdo_formulation_factory][gemseo_umdo.formulation.factory.umdo_formulation_factory].
- BREAKING CHANGE: the enumeration `gemseo_umdo.formulations.DOE_ALGO_NAMES`
  is renamed [DOEAlgorithmName][gemseo_umdo.formulation.DOEAlgorithmName].
- BREAKING CHANGE:
  [Sampling.callbacks][gemseo_umdo.formulation.sampling.Sampling.callbacks]
  only contains the callbacks added by the user;
  with `estimate_statistics_iteratively=True`,
  it no longer contains the iterative estimations of the statistics,
  which are passed to the DOE algorithm at each sampling
  and estimate both the statistics and,
  when the Jacobians of the outputs are evaluated, their Jacobians.
- [Sampling][gemseo_umdo.formulation.sampling.Sampling]
  with `estimate_statistics_iteratively=False`
  reads the samples of the outputs and of their gradients at each design point
  in a single pass over the database of the evaluations of the disciplines,
  instead of one pass per output and per gradient,
  which reduces the cost of this option.
- BREAKING CHANGE:
  [Sampling][gemseo_umdo.formulation.sampling.Sampling]
  raises a `ValueError` when estimating a variance, a standard deviation
  or a margin
  of an output that is available at a single sample of the uncertain variables,
  e.g. because the DOE algorithm generates a single sample,
  as [SequentialSampling][gemseo_umdo.formulation.sequential_sampling.SequentialSampling]
  does at its first iteration with `initial_n_samples=1`,
  or because the evaluation fails at the other ones,
  or the Jacobian of such a statistic
  when the output and its gradient are both available at a single sample;
  previously,
  with `estimate_statistics_iteratively=True` (default),
  such a variance or standard deviation and its Jacobian were zero
  and such a margin and its Jacobian were those of the mean,
  and with `estimate_statistics_iteratively=False`,
  such a statistic was NaN and its Jacobian raised a `ZeroDivisionError`.
- BREAKING CHANGE:
  every U-MDO formulation,
  e.g. [Sampling][gemseo_umdo.formulation.sampling.Sampling],
  [TaylorPolynomial][gemseo_umdo.formulation.taylor_polynomial.TaylorPolynomial],
  [ControlVariate][gemseo_umdo.formulation.control_variate.ControlVariate],
  [Surrogate][gemseo_umdo.formulation.surrogate.Surrogate]
  and [PCE][gemseo_umdo.formulation.pce.PCE],
  rejects a margin with a zero factor,
  as such a margin is the mean:
  [Margin_Settings][gemseo_umdo.statistic.settings.margin.Margin_Settings]
  raises a `ValueError` when `factor` is zero;
  use the statistic `"Mean"` instead.
- BREAKING CHANGE:
  the default dispersion $\delta$ of an uncertain variable of
  [AdvancedBeamRandomSpace][gemseo_umdo.problem.beam_model.advanced_random_space.AdvancedBeamRandomSpace]
  is 5% of its nominal value $\mu$ for the positive variables,
  1 degree for the angles `alpha` and `beta`,
  instead of about 57 degrees,
  and 5% of the nominal values of `b` and `h`
  for the coordinates `dy` and `dz` respectively,
  instead of 1.0 for all the variables,
  which gave very uneven levels of uncertainty,
  e.g. an almost deterministic Young modulus `E`
  and a thickness `t` varying by ±40%.
  A non-positive nominal value of a positive variable raises a `ValueError`.
- Requesting the Jacobian of a statistic that the U-MDO formulation cannot estimate,
  e.g. `"Probability"` with [Sampling][gemseo_umdo.formulation.sampling.Sampling]
  or any statistic with [Surrogate][gemseo_umdo.formulation.surrogate.Surrogate],
  raises a `NotImplementedError` naming the statistic, the output and the formulation;
  a U-scenario whose driver requires this Jacobian
  raises it before executing the driver, so before sampling the disciplines.
- BREAKING CHANGE:
  the argument `variable_names` of
  [UncertainCouplingGraph.draw()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.draw]
  was renamed to `coupling_names`,
  as it selects the coupling variables drawn as edges between disciplines,
  the input and output variables being selected with `input_names` and `output_names`;
  it raises a `ValueError` naming the variables
  that are not variables of interest defined at instantiation;
  previously, such a variable was ignored if it was not a coupling variable
  and raised a `KeyError` otherwise.
- [UncertainCouplingGraph.draw()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.draw]
  scales the thickness of the edges by the largest finite dispersion,
  made non-negative,
  so that the most dispersed coupling is drawn with the maximum thickness
  and the other non-degenerate couplings with a thickness of at least
  `minimum_thickness` (default: 0.1), a field of
  [ThicknessEncodingSettings][gemseo_umdo.visualization.uncertain_coupling_graph.ThicknessEncodingSettings];
  previously, the thickness was the dispersion times the maximum thickness,
  which could exceed the maximum thickness
  as a dispersion measure can be greater than 1;
  the default maximum thickness is 5 instead of 30,
  which was too thick for the most dispersed coupling.
- BREAKING CHANGE:
  the setting `quality_cv_n_folds` of
  [Surrogate_Settings][gemseo_umdo.formulation.surrogate_settings.Surrogate_Settings]
  and [PCE_Settings][gemseo_umdo.formulation.pce_settings.PCE_Settings]
  must be greater than or equal to 2;
  with a single fold,
  the regressor was trained and tested with the same samples,
  so that the test quality was the learning quality;
  use `quality_cv_compute=False` to disable the cross-validation.

### Removed

- Support for Python 3.10.
- BREAKING CHANGE: `UDOEScenario` was removed, as GEMSEO 7 removed `DOEScenario`;
  use [UMDOScenario][gemseo_umdo.scenario.mdo.UMDOScenario]
  with the settings of a DOE algorithm to sample a U-MDO problem,
  or [UEvaluationScenario][gemseo_umdo.scenario.evaluation.UEvaluationScenario]
  to evaluate statistics without objective or constraints.
- BREAKING CHANGE: `SobolGraph.DEFAULT_FILE_PATH`, which had no effect.
- BREAKING CHANGE: `Sampling.jacobian_callbacks`;
  use [Sampling.callbacks][gemseo_umdo.formulation.sampling.Sampling.callbacks],
  which are also called when estimating the Jacobians of the statistics.
- BREAKING CHANGE: `Sampling.input_data_to_output_samples`
  and `Surrogate.input_data_to_output_samples`, which were not used.

### Fixed

- The names of the [Surrogate][gemseo_umdo.formulation.surrogate.Surrogate]
  and [ControlVariate][gemseo_umdo.formulation.control_variate.ControlVariate]
  U-MDO formulations show the number of samples of the DOE settings,
  e.g. `Surrogate[MDF; OT_HALTON(20)]`;
  previously, they showed `None` when `n_samples` was not set.
- The name of the [Sampling][gemseo_umdo.formulation.sampling.Sampling]
  U-MDO formulation ends with `]`
  when the DOE settings have no field `n_samples`,
  e.g. `Sampling[MDF; CustomDOE]`.
- [SobolGraph.from_pce()][gemseo_umdo.visualization.sobol_graph.SobolGraph.from_pce]
  uses the Sobol' indices of the requested output
  when an output placed before it has another size;
  previously, it used those of another output component.
- [SobolGraph.from_analysis()][gemseo_umdo.visualization.sobol_graph.SobolGraph.from_analysis]
  and [SobolGraph.from_pce()][gemseo_umdo.visualization.sobol_graph.SobolGraph.from_pce]
  raise a `ValueError`
  when `output_component` is out of the range of the output;
  previously, they used the Sobol' indices of another output component
  or raised an `IndexError`.
- [SobolGraph.from_analysis()][gemseo_umdo.visualization.sobol_graph.SobolGraph.from_analysis]
  and [SobolGraph.from_pce()][gemseo_umdo.visualization.sobol_graph.SobolGraph.from_pce]
  raise a `TypeError` with an explicit message
  when `output_component` is not an integer, including a `bool`;
  previously, a `bool` meant the component 0 or 1.
- [SobolGraph.from_analysis()][gemseo_umdo.visualization.sobol_graph.SobolGraph.from_analysis]
  raises a `ValueError`
  when `output_name` is not an output name;
  previously, it raised a `KeyError`.
- [Sampling][gemseo_umdo.formulation.sampling.Sampling]
  with `estimate_statistics_iteratively=True` (default)
  counts the samples equal to the threshold
  when estimating a probability with `greater=True`,
  as with `estimate_statistics_iteratively=False`,
  i.e. it estimates `P[f >= t]` instead of `P[f > t]`.
- [UncertainCouplingGraph][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph]
  accepts a single-use iterable of variable names, e.g. a generator, at instantiation;
  previously, this iterable was exhausted at instantiation
  and [draw()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.draw]
  drew no edge.
- [UncertainCouplingGraph.draw()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.draw]
  raises a `ValueError`
  when `dispersion_measure` is not the name of a dispersion measure;
  previously, it raised a `KeyError`.
- The sampling-based U-MDO formulations sample the disciplines once per design point
  to estimate the objective and the constraints,
  instead of 1 + number of constraints times
  for [Sampling][gemseo_umdo.formulation.sampling.Sampling]
  with `estimate_statistics_iteratively=True` (default)
  and twice for the other ones.
  When the driver requires the gradients and they are not approximated,
  this sampling is also used to estimate the gradients of all the statistics,
  instead of a second one;
  the disciplines are then linearized at every design point,
  including those where only the statistics are required,
  e.g. the line search points of a gradient-based optimizer,
  and the statistics of an output are estimated
  from the samples where its gradient is available too
  (see
  [BaseUMDOFormulation.estimate_statistic_jacobians][gemseo_umdo.formulation.core.base.BaseUMDOFormulation.estimate_statistic_jacobians]).
  Otherwise, the results are the same, except for
  [SequentialSampling][gemseo_umdo.formulation.sequential_sampling.SequentialSampling],
  which now increases the number of samples only when sampling a new design point,
  instead of once per statistic,
  and uses $N_k$ samples at the $k$-th iteration
  for all the statistics and their gradients,
  as documented.
- When [Sampling][gemseo_umdo.formulation.sampling.Sampling] estimates
  the Jacobians of the statistics,
  it estimates the statistics of an output and their Jacobians
  from the same samples, i.e. those where both the output and its gradient
  are available, whatever `estimate_statistics_iteratively`;
  with `estimate_statistics_iteratively=False`,
  the statistics also used the samples where only the output was available,
  so that a gradient-based optimizer could get a gradient
  inconsistent with the value of the statistic.
  With `estimate_statistics_iteratively=True`,
  a sample whose evaluation raises an error is still discarded for all the outputs,
  as the DOE algorithm skips it.
- [PCE][gemseo_umdo.formulation.pce.PCE] fits the polynomial chaos expansion
  once per design point to estimate the statistics and their gradients,
  instead of once per statistic and once more per gradient.
- [Sampling][gemseo_umdo.formulation.sampling.Sampling]
  with `estimate_statistics_iteratively=True` (default)
  estimates correctly two statistics of the same output and of the same type
  with different parameters,
  e.g. two ``"Margin"`` with different factors;
  previously, both returned the value of the last one.
- [Sampling][gemseo_umdo.formulation.sampling.Sampling]
  with `estimate_statistics_iteratively=True` (default)
  no longer lists `"BaseCentralMoment"` among its available statistics
  and no longer accepts it as a statistic name.
- [AdvancedBeamRandomSpace][gemseo_umdo.problem.beam_model.advanced_random_space.AdvancedBeamRandomSpace]
  uses the standard deviation $\sigma=\delta/3$
  for a truncated normal variable whose dispersion $\delta$ is passed by the user,
  as documented;
  previously, it used $\sigma=\delta$,
  making the distribution 3 times too wide;
  its support is now $[\mu-\delta,\mu+\delta]$
  instead of $[\mu-3\delta,\mu+3\delta]$.
- [AdvancedBeamRandomSpace][gemseo_umdo.problem.beam_model.advanced_random_space.AdvancedBeamRandomSpace]
  centers the uniform distributions of `b`, `h`, `t` and `L`
  on the `nominal_values` passed by the user;
  previously, it ignored them and used the default values.
- [Sampling][gemseo_umdo.formulation.sampling.Sampling]
  with `estimate_statistics_iteratively=False`
  estimates the statistics of an output
  from the samples at which this output and, if required, its gradient were computed,
  discarding those at which the evaluation failed before,
  e.g. at the evaluation of a gradient;
  previously,
  the samples of these outputs were no longer aligned
  with those of the other outputs and of the gradients.
  For each sampling of the uncertain variables,
  it logs a single warning listing the outputs
  that are missing at some samples generated by the DOE algorithm,
  e.g. because their evaluation failed,
  with the numbers of samples used to estimate their statistics
  (and their Jacobians, from the samples where the gradients are also available),
  and those whose gradient is missing at all of them,
  and raises a `ValueError` when estimating a statistic of an output
  that is not available at any of them,
  or the Jacobian of a statistic of an output
  whose gradient is not available at any of them,
  e.g. because the DOE algorithm does not store the Jacobian.
- [ControlVariate][gemseo_umdo.formulation.control_variate.ControlVariate]
  estimates the statistics of an output
  from the samples of the uncertain variables
  generated by the DOE algorithm
  at which this output was computed
  and from the predictions of the control variate at these samples,
  discarding those at which its evaluation failed;
  previously,
  the samples of this output were no longer aligned with the predictions,
  which raised an error or biased the statistics.
  For each sampling of the uncertain variables,
  it logs a single warning listing the outputs
  that are missing at some samples generated by the DOE algorithm,
  with the numbers of samples used to estimate their statistics,
  and raises a `ValueError` when estimating a statistic of an output
  that is not available at any of them
  or at fewer of them than this statistic requires,
  e.g. a variance, a standard deviation or a margin from a single sample.
  Without regressor,
  when the evaluation of an output or of its Jacobian
  at the mean of the uncertain variables fails,
  it logs the error
  and raises a `ValueError` when estimating a statistic of this output only;
  previously, the statistics of all the outputs could not be estimated.
  It also estimates the statistics
  when the DOE settings set `use_database` to `False`,
  which previously raised a `KeyError`.
- [Sampling][gemseo_umdo.formulation.sampling.Sampling]
  with `estimate_statistics_iteratively=False`
  uses a sample generated several times by the DOE algorithm,
  e.g. by a custom DOE,
  as many times as it is generated;
  previously, it was used once, which biased the statistics.
- [Sampling][gemseo_umdo.formulation.sampling.Sampling]
  with `estimate_statistics_iteratively=True` (default)
  estimates the Jacobian of a statistic at a design point
  where the statistic has not been estimated yet;
  previously, it raised an `AttributeError`.
  It raises a `ValueError` when estimating a statistic of an output
  that is not available at any sample of the uncertain variables,
  e.g. because its evaluation failed;
  previously, it raised an `AttributeError`.
  An error raised while sampling the uncertain variables at a design point
  no longer alters the statistics estimated at the next design points.
  As with `estimate_statistics_iteratively=False`,
  it logs a single warning per sampling of the uncertain variables
  listing the outputs that are missing at some samples
  generated by the DOE algorithm,
  with the numbers of samples used to estimate their statistics
  or their Jacobians;
  previously, these samples were skipped silently.
  Unlike with `estimate_statistics_iteratively=False`,
  a sample at which the evaluation of an output or of a gradient raises an error
  is not used for any output,
  as the DOE algorithm skips it,
  whereas the non-iterative estimation uses the outputs and gradients
  evaluated before the error;
  in particular,
  when the gradient of an output fails at all the samples,
  the `ValueError` points to the output instead of its gradient.
- [MLMCPilotFactory][gemseo_umdo.statistic.multilevel.mlmc.pilot.factory.MLMCPilotFactory]
  searches the pilots in the package
  `gemseo_umdo.statistic.multilevel.mlmc.pilot`;
  previously, it searched a non-existent package
  and reported it in its failed imports.
- When adding the objective, a constraint or an observable fails,
  e.g. because of invalid statistic parameters
  as in `scenario.add_observable("o", "Mean", foo=1)`
  or because its name is already used by another function,
  the U-MDO formulations are left unchanged,
  as when adding an observable already observed;
  previously, the output was still added as an observable
  of the problem of their MDO formulation.
- The U-MDO formulations reuse the data computed at a design point
  even if the caller modifies the array of this design point in place
  after the evaluation;
  previously, they sampled the disciplines again.
- The U-MDO formulations and their settings
  no longer change the settings passed by the user:
    - [Sampling_Settings][gemseo_umdo.formulation.sampling_settings.Sampling_Settings],
      [Surrogate_Settings][gemseo_umdo.formulation.surrogate_settings.Surrogate_Settings]
      and their subclasses
      always store a copy of `doe_algo_settings`
      and set the `n_samples` and the default `seed` of this copy;
      previously, they changed the DOE settings passed by the user;
    - [Sampling][gemseo_umdo.formulation.sampling.Sampling]
      no longer changes the `callbacks`, `eval_jac` and `evaluate_observable_jacobian`
      of the settings of its DOE algorithm,
      even when a sampling fails;
      previously, a sampling left `eval_jac` and `evaluate_observable_jacobian`
      set to `True` in these settings when it estimated the gradients
      and a failed sampling left its callbacks in them;
    - [Sampling][gemseo_umdo.formulation.sampling.Sampling]
      no longer sets `estimate_statistics_iteratively` to `False`
      in its settings when `samples_directory_path` is defined;
    - [SequentialSampling][gemseo_umdo.formulation.sequential_sampling.SequentialSampling]
      no longer changes the `n_samples` of the settings of its DOE algorithm;
      previously, it set it to `initial_n_samples`
      and then increased it during the optimization;
      its name now shows this maximum number of samples
      instead of `initial_n_samples`;
    - [Surrogate][gemseo_umdo.formulation.surrogate.Surrogate]
      and [PCE][gemseo_umdo.formulation.pce.PCE]
      no longer change the `eval_jac` and `evaluate_observable_jacobian`
      of the settings of their DOE algorithm;
      previously, a sampling left them set to `True` in these settings
      when it computed the Jacobians;
    - [PCE][gemseo_umdo.formulation.pce.PCE]
      no longer changes the `use_special_jacobian_data`
      of the settings of its regressor;
      previously, a training of the regressor set it to the value of this training;
    - [PCE][gemseo_umdo.formulation.pce.PCE],
      [Surrogate][gemseo_umdo.formulation.surrogate.Surrogate]
      and [ControlVariate][gemseo_umdo.formulation.control_variate.ControlVariate]
      no longer change the settings of their regressor and their nested settings;
      previously, a training could change them,
      e.g. an `FCERegressor` set the `fit_intercept` of its `linear_model_fitter_settings` to `False`.
- [SequentialSampling_Settings][gemseo_umdo.formulation.sequential_sampling_settings.SequentialSampling_Settings]
  raises a `ValidationError`
  when `initial_n_samples` is greater than the number of samples of the DOE settings,
  and [SequentialSampling][gemseo_umdo.formulation.sequential_sampling.SequentialSampling]
  raises a `ValueError` when this number is changed afterwards below `initial_n_samples`;
  previously,
  [SequentialSampling][gemseo_umdo.formulation.sequential_sampling.SequentialSampling]
  started with more samples than this maximum.
- [SequentialSampling][gemseo_umdo.formulation.sequential_sampling.SequentialSampling]
  raises a `ValueError` stating the sampling size and its origin
  when `n_samples_increment` makes it non-positive, non-integer or NaN;
  previously, it raised the `ValidationError` of the DOE settings,
  and used the maximum sampling size instead of a NaN
  or of a non-integer size above this maximum.
- The coefficient of variation used as dispersion measure by
  [UncertainCouplingGraph][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph]
  is computed component-wise,
  i.e. the standard deviation of each component of a coupling variable
  is normalized by the mean of this component;
  previously, it was normalized by the mean of all the components,
  which changed the thickness of the edges of a vector coupling variable.
- [UncertainCouplingGraph.draw()][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph.draw]
  draws an edge of maximum thickness for an infinite dispersion,
  e.g. the coefficient of variation of a non-constant component whose mean is zero,
  and a thin gray dashed edge for a zero or undefined dispersion,
  e.g. a constant component
  or the coefficient of variation of a component equal to zero,
  or for a standardized dispersion below `degeneracy_threshold` (default: `1e-6`),
  e.g. the round-off error of a constant component,
  or leaves it out with `show_degenerate_couplings=False`;
  previously, the thickness of these edges was `inf`, `0` or `nan`,
  and the label of an edge of zero or undefined thickness was drawn without its line.
- The qualities of the regressor stored by
  [Surrogate][gemseo_umdo.formulation.surrogate.Surrogate]
  and [PCE][gemseo_umdo.formulation.pce.PCE] at a design point
  are those of the regressor trained at this design point;
  previously,
  they could be those of an earlier design point
  when several statistics were estimated,
  or those of a point perturbed to approximate a gradient by finite differences.
- The qualities of the regressor stored by
  [Surrogate][gemseo_umdo.formulation.surrogate.Surrogate]
  and [PCE][gemseo_umdo.formulation.pce.PCE]
  have one value per output component,
  equal to NaN when the quality is undefined,
  e.g. the R2 measure with a single training sample,
  in which case a warning is logged;
  previously,
  the quality was empty for some outputs
  and the export of the optimization problem to HDF raised an error.
- [Surrogate][gemseo_umdo.formulation.surrogate.Surrogate]
  and [PCE][gemseo_umdo.formulation.pce.PCE]
  handle fewer training samples than `quality_cv_n_folds`:
  the cross-validation uses as many folds as training samples (leave-one-out),
  or is skipped in the case of a single training sample,
  and a warning is logged;
  previously,
  most of the regressors,
  e.g. [PCERegressor][gemseo.machine_learning.regression.model.pce.PCERegressor]
  and [LinearRegressor][gemseo.machine_learning.regression.model.linreg.LinearRegressor],
  raised an error.

## Version 4.3.0 (October 2025)

### Added

- The U-MDO formulation [PCE][gemseo_umdo.formulation.pce.PCE] can support any type of
  [BaseFCERegressor][gemseo.machine_learning.regression.core.base_fce.BaseFCERegressor],
  e.g., [PCERegressor][gemseo.machine_learning.regression.model.pce.PCERegressor] (default)
  and [FCERegressor][gemseo.machine_learning.regression.model.fce.FCERegressor].
- Support for Python 3.13.

### Removed

- Support for Python 3.9.

## Version 4.2.0 (August 2025)

### Added

- The [ControlVariate][gemseo_umdo.formulation.control_variate.ControlVariate] U-MDO formulation can create the control variates from any [BaseRegressor][gemseo.machine_learning.regression.core.base_regressor.BaseRegressor] using the arguments `regressor_settings` (for defining the regressor) and `regressor_doe_algo_settings` (for creating the training dataset). By default, this U-MDO formulation uses control variates based on Taylor polynomials.
- The subpackage [truss][gemseo_umdo.problem.truss] includes modules for implementing a truss structure problem from the literature.
- The function [create_noising_discipline_chain][gemseo_umdo.discipline.noiser.util.create_noising_discipline_chain] returns a disciplines chain to noise input variables.
  This function is used by the `UDOEScenario` and [UMDOScenario][gemseo_umdo.scenario.mdo.UMDOScenario]
  when the argument ``uncertain_design_variables`` is set to noise design variables.
  In the case of bi-level formulations,
  it may be preferable to use this function directly rather than through this argument,
  as illustrated in an example of the documentation.
- The argument `n_samples_increment` of
  the [SequentialSampling][gemseo_umdo.formulation.sequential_sampling.SequentialSampling] U-MDO formulation
  can be either the increment of the sampling size
  or a function computing this increment from the current sampling size.
- The U-MDO formulations [Surrogate][gemseo_umdo.formulation.surrogate.Surrogate]
  and [PCE][gemseo_umdo.formulation.pce.PCE]
  store the quality of the surrogate models in the database attached to the scenario
  (see `scenario.formulation.optimization_problem.database`).

### Fixed

- The iterative Monte Carlo estimation of statistics when used for derivatives.

## Version 4.1.0 (April 2025)

### Added

- A [SobolGraph][gemseo_umdo.visualization.sobol_graph.SobolGraph] can be defined
  from a [PCERegressor][gemseo.machine_learning.regression.model.pce.PCERegressor]
  by using its [from_pce][gemseo_umdo.visualization.sobol_graph.SobolGraph.from_pce] method.

### Fixed

- The [PCE][gemseo_umdo.formulation.pce.PCE] U-MDO formulation handles the case
  where the uncertain space dimension is greater than 1
  and the derivatives with respect to the design variables are requested.
- The [Sampling][gemseo_umdo.formulation.sampling.Sampling] U-MDO formulation handles the case
  where the estimation of the standard deviation is zero
  and the derivatives with respect to the design variables are requested.

## Version 4.0.0 (March 2025)

### Added

- Each [BaseUMDOFormulation][gemseo_umdo.formulation.core.base.BaseUMDOFormulation]
  has a Pydantic model to define its settings.
  For example,
  [Sampling_Settings][gemseo_umdo.formulation.sampling_settings.Sampling_Settings]
  is the Pydantic model for the [Sampling][gemseo_umdo.formulation.sampling.Sampling] U-MDO formulation.
- The U-MDO formulations
  [Sampling][gemseo_umdo.formulation.sampling.Sampling],
  [SequentialSampling][gemseo_umdo.formulation.sequential_sampling.SequentialSampling]
  and [PCE][gemseo_umdo.formulation.pce.PCE]
  are differentiable,
  so that gradient-based optimizer can be used
  when the multidisciplinary process is differentiable.
- The U-MDO formulation [PCE][gemseo_umdo.formulation.pce.PCE] has a new option `approximate_statistics_jacobians`
  to approximate the Jacobians of the mean, standard deviation and variance with respect to the design variables
  at no extra cost,
  if you do not want to compute the derivatives of the disciplines to reduce the calculation budget
  or approximate these Jacobians by finite differences.
  The approximation uses the technique proposed by Mura _et al._ (2020)
  and is parametrized by the option `differentiation_step` (default: `1e-6`).
- [UOptAsUMDOScenario][gemseo_umdo.problem.uopt_as_umdo_scenario.UOptAsUMDOScenario]
  can make a monodisciplinary optimization problem under uncertainty multidisciplinary.
- An example illustrates the use of the [BiLevel][gemseo.formulation.bilevel.BiLevel] MDO formulation
  in the U-MDO formulation [Sampling][gemseo_umdo.formulation.sampling.Sampling].

### Changed

- API CHANGE:
  `UDOEScenario`
  and [UMDOScenario][gemseo_umdo.scenario.mdo.UMDOScenario]
  no longer have a default statistic estimation technique.
  The `statistic_estimation_settings` argument must be defined.
- API CHANGE:
  The `statistic_estimation` and `statistic_estimation_parameters` keyword arguments of
  `UDOEScenario`
  and [UMDOScenario][gemseo_umdo.scenario.mdo.UMDOScenario]
  have been replaced by the positional argument `statistic_estimation_settings`,
  which is a Pydantic model.
- API CHANGE:
  The statistic estimation settings of
  a [BaseUMDOFormulation][gemseo_umdo.formulation.core.base.BaseUMDOFormulation]
  passed as positional and keyword arguments
  have been replaced by the unique positional argument `settings_model`,
  which is a Pydantic model.

## Fixed

- The bug related to the way
  [ControlVariate][gemseo_umdo.formulation.control_variate.ControlVariate]
  and [TaylorPolynomial][gemseo_umdo.formulation.taylor_polynomial.TaylorPolynomial]
  use non-normalized data has been corrected.
- `UDOEScenario`
  and [UMDOScenario][gemseo_umdo.scenario.mdo.UMDOScenario]
  now accept disciplines with variables that are floats rather than NumPy arrays.

## Version 3.0.0 (November 2024)

### Added

- Support GEMSEO v6.
- Support for Python 3.12.
- The U-MDO formulation [PCE][gemseo_umdo.formulation.pce.PCE] creates a polynomial chaos expansion (PCE)
  over the uncertain space at each iteration of the optimization loop and uses the coefficients of the PCE
  to estimate the following statistics: `Mean`, `StandardDeviation`, `Margin` and `Variance`.
- The U-MDO formulation [Surrogate][gemseo_umdo.formulation.surrogate.Surrogate] creates a surrogate model
  over the uncertain space at each iteration of the optimization loop and uses Monte Carlo sampling
  to estimate the following statistics: `Mean`, `StandardDeviation`, `Margin`, `Probability` and `Variance`.
- The U-MDO formulations
  [Sampling][gemseo_umdo.formulation.sampling.Sampling] and
  [SequentialSampling][gemseo_umdo.formulation.sequential_sampling.SequentialSampling]
  have an option `samples_directory_path`
  to save the samples at each iteration of the algorithm chosen for the execution of the
  `UDOEScenario`
  or [UMDOScenario][gemseo_umdo.scenario.mdo.UMDOScenario].
- The U-MDO formulation [SequentialSampling][gemseo_umdo.formulation.sequential_sampling.SequentialSampling]
  has an option `estimate_statistics_iteratively` (default: `True`)
  to compute the statistics iteratively
  and so do not store the samples in a `Database`.
- The dictionary argument `uncertain_design_variables` of
  `UDOEScenario`
  and [UMDOScenario][gemseo_umdo.scenario.mdo.UMDOScenario]
  can now accept values such as `("+", "u")` and `("*", "u")`
  to noise the corresponding key `x` as `x = dv_x + u` and `x = dv_x * (1 + u)`
  where `x` is a discipline input made uncertain by the random variable `u`.
- [AdditiveNoiser][gemseo_umdo.discipline.noiser.additive.AdditiveNoiser]
  and
  [MultiplicativeNoiser][gemseo_umdo.discipline.noiser.multiplicative.MultiplicativeNoiser]
  are disciplines to noise a design variable $x$ as $X=x+U$ and $X=x(1+U)$ respectively
  where $U$ is a random variable.
  [BaseNoiser][gemseo_umdo.discipline.noiser.base.BaseNoiser]
  can be used to create other noising disciplines
  and a specific
  [NoiserFactory][gemseo_umdo.discipline.noiser.factory.NoiserFactory]
  is available.
- [ControlVariate][gemseo_umdo.formulation.control_variate.ControlVariate],
  a new [BaseUMDOFormulation][gemseo_umdo.formulation.core.base.BaseUMDOFormulation]
  estimating the statistics with a control variate technique based on Taylor polynomials.

### Changed

- The default value of the `initial_n_samples` argument of
  [SequentialSampling][gemseo_umdo.formulation.sequential_sampling.SequentialSampling]
  is 2 instead of 1,
  because the default DOE algorithm (`"OT_OPT_LHS"`) requires at least 2 samples.
- `gemseo_umdo.scenarios._uscenario._UScenario` renamed to `gemseo_umdo.scenarios.base_u_scenario.BaseUScenario`.
- API CHANGE: `gemseo_umdo.statistics.mlmc.pilots.pilot.MLMCPilot` renamed to `gemseo_umdo.statistics.mlmc.pilots.base_mlmc_pilot.BaseMLMCPilot`.
- API CHANGE: `gemseo_umdo.statistics.mlmc_mlcv.pilots.pilot.MLMCMLCVPilot` renamed to `gemseo_umdo.statistics.mlmc_mlcv.pilots.base_mlmc_mlcv_pilot.BaseMLMCMLCVPilot`.
- API CHANGE: `gemseo_umdo.statistics.pilot.Pilot` renamed to `gemseo_umdo.statistics.base_pilot.BasePilot`.
- API CHANGE: `gemseo_umdo.formulations.formulation.UMDOFormulation` renamed to `gemseo_umdo.formulations.base_umdo_formulation.BaseUMDOFormulation`.
- API CHANGE: `gemseo_umdo.formulations.statistics` is now a protected package.
- API CHANGE: `gemseo_umdo.formulations.functions` is now a protected package.
- The [BeamConstraints][gemseo_umdo.problem.beam_model.constraints.BeamConstraints] discipline
  computed outputs of the form `a/(b+eps)` where `eps` was used to avoid division by zero.
  Now,
  this discipline computes outputs of the form `b/a`
  as `a` is never zero.

### Fixed

- The U-MDO formulation [Sampling][gemseo_umdo.formulation.sampling.Sampling]
  works properly when the option `estimate_statistics_iteratively` is `True`
  and the DOE option `n_processes` is greater than 1.
- The docstring of the `uncertain_design_variables` argument of
  `UDOEScenario`
  and [UMDOScenario][gemseo_umdo.scenario.mdo.UMDOScenario]
  explains that specifying a value such as `"{} + u"` at key `"x"`
  assumes that both the uncertain design variable `"x"`
  and the uncertain variable `"u"` are scalar variables.
- The discipline transforming the design variables into uncertain design variables
  is placed before the user's disciplines;
  by doing so,
  the uncertain design variables can be propagated
  through the multidisciplinary process
  even with MDO formulations that do not ensure the satisfaction of couplings,
  such as [DisciplinaryOpt][gemseo.formulation.disciplinary_opt.DisciplinaryOpt].

## Version 2.0.1 (January 2024)

### Fixed

- The U-MDO formulations handle the finite-difference approximation of derivatives.

## Version 2.0.0 (December 2023)

### Added

- Support for Python 3.11.
- A web documentation.
- The heat equation problem (
  [HeatEquationConfiguration][gemseo_umdo.problem.heat_equation.configuration.HeatEquationConfiguration],
  [HeatEquationDiscipline][gemseo_umdo.problem.heat_equation.discipline.HeatEquation],
  [HeatEquationModel][gemseo_umdo.problem.heat_equation.model.HeatEquationModel]
  and [HeatEquationUncertainSpace][gemseo_umdo.problem.heat_equation.random_space.HeatEquationRandomSpace])
  to illustrate the algorithms [MLMC][gemseo_umdo.statistic.multilevel.mlmc.mlmc.MLMC]
  and [MLMCMLCV][gemseo_umdo.statistic.multilevel.mlmc_mlcv.mlmc_mlcv.MLMCMLCV].
- The [MLMC][gemseo_umdo.statistic.multilevel.mlmc.mlmc.MLMC] and
  the [MLMCMLCV][gemseo_umdo.statistic.multilevel.mlmc_mlcv.mlmc_mlcv.MLMCMLCV]
  algorithms to estimate a statistic of the output of a function
  whose input is random.
- The [MonteCarloSampler][gemseo_umdo.monte_carlo_sampler.MonteCarloSampler]
  to sample vectorized functions.
- [UncertainCouplingGraph][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph]
  has a new option `save` (default: `True`).
- The U-MDO formulation [Sampling][gemseo_umdo.formulation.sampling.Sampling]
  has an option `estimate_statistics_iteratively` (default: `True`)
  to compute the statistics iteratively
  and so do not store the samples in a `Database`.
- The package `gemseo_umdo.formulations.functions` contains the `MDOFunction`s
  used by a [UMDOFormulation][gemseo_umdo.formulation.core.base.BaseUMDOFormulation]
  to compute the statistics of the objective, constraints and observables.
- The logs of the `UDOEScenario`
  and [UMDOScenario][gemseo_umdo.scenario.mdo.UMDOScenario]
  include the uncertain space.

### Changed

- Setting the argument `n_samples`
  of the U-MDO formulation [Sampling][gemseo_umdo.formulation.sampling.Sampling]
  is mandatory for many DOE algorithms
  but optional in the case where
  the DOE algorithm does not consider a `n_samples` argument to generate the samples.
- The estimator of the `Variance`
  used by the U-MDO formulation [Sampling][gemseo_umdo.formulation.sampling.Sampling]
  with `estimate_statistics_iteratively=False` is now unbiased.
- API changes:
    - The options of the statistics estimators
    are now set at instantiation instead of execution.
    - `gemseo_umdo.estimators` has been renamed to `gemseo_umdo.formulations.statistics`.
- The log of the statistics no longer includes design variables and uncertain inputs
  (e.g. `E[y(x; u)]`),
  but only uncertain output (e.g. `E[y]`) to avoid display problems in large dimensions.

### Fixed

- The `UDOEScenario`
  and [UMDOScenario][gemseo_umdo.scenario.mdo.UMDOScenario]
  maximize the statistic of the objective
  when the argument `maximize_objective` is set to `True`.
- The log of the objective and constraint is now consistent
  with the arguments `maximize_objective` and `constraint_name`.

### Removed

- Support for Python 3.8.

## Version 1.1.1 (October 2023)

### Fixed

- One test was not compatible with GEMSEO 5.1+.

## Version 1.1.0 (June 2023)

### Added

- The beam problem ([Beam][gemseo_umdo.problem.beam_model.discipline.Beam],
  [BeamConstraints][gemseo_umdo.problem.beam_model.constraints.BeamConstraints],
  [BeamUncertainSpace][gemseo_umdo.problem.beam_model.random_space.BeamRandomSpace]
  and [BeamDesignSpace][gemseo_umdo.problem.beam_model.design_space.BeamDesignSpace]
  to benchmark robust optimization algorithms.
- [TaylorPolynomial][gemseo_umdo.formulation.taylor_polynomial.TaylorPolynomial],
  a new [UMDOFormulation][gemseo_umdo.formulation.core.base.BaseUMDOFormulation]
  estimating the statistics with Taylor polynomials.
- [SequentialSampling][gemseo_umdo.formulation.sequential_sampling.SequentialSampling],
  a new [UMDOFormulation][gemseo_umdo.formulation.core.base.BaseUMDOFormulation]
  estimating the statistics with sequential sampling.
- [UncertainCouplingGraph][gemseo_umdo.visualization.uncertain_coupling_graph.UncertainCouplingGraph]
  to visualize the dispersion of the coupling variables.
- [SobolGraph][gemseo_umdo.visualization.sobol_graph.SobolGraph]
  to visualize the first-, second- and total-order Sobol' indices.
- The set of [SpringMassModel][gemseo_umdo.problem.spring_mass_model.model.SpringMassModel],
  [SpringMassDiscipline][gemseo_umdo.problem.spring_mass_model.discipline.SpringMassDiscipline]
  and [SpringMassUncertainSpace][gemseo_umdo.problem.spring_mass_model.random_space.SpringMassRandomSpace]
  is a use case based on a spring-mass system.

### Fixed

- The `_UScenario` no longer changes the list of disciplines passed by the user.

## Version 1.0.1 (January 2023)

### Changed

- API change: the argument `statistic_estimation_options`
  of [UMDOFormulation][gemseo_umdo.formulation.core.base.BaseUMDOFormulation]
  has been renamed to `statistic_estimation_parameters`.
- API change: `UMDOFormulation._processed_functions` replaces `Sampling.processed_functions`.

## Version 1.0.0 (July 2022)

First release.
