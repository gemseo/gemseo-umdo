<!--
Copyright 2021 IRT Saint Exupéry, https://www.irt-saintexupery.com

This work is licensed under the Creative Commons Attribution-ShareAlike 4.0
International License. To view a copy of this license, visit
http://creativecommons.org/licenses/by-sa/4.0/ or send a letter to Creative
Commons, PO Box 1866, Mountain View, CA 94042, USA.
-->
# MDO under uncertainty

This section describes the design of
the [discipline][gemseo_umdo.discipline],
[formulation][gemseo_umdo.formulation]
and [scenario][gemseo_umdo.scenario]
subpackages
used to define and solve an MDO problem under uncertainty.

!!! info

    Open the [explanations](../explanations/umdo/index.md) for general information, e.g. concepts, API, examples, etc.

## Tree structure

```tree
gemseo_umdo
  discipline # Subpackage including disciplines
    noiser # Subpackage including noising disciplines, their factory and the chain builder
      additive.py # Noising discipline adding a random variable to a deterministic one
      base.py # Base class for noising disciplines
      factory.py # Factory of noising disciplines
      multiplicative.py # Noising discipline multiplying a deterministic variable by a random one
      util.py # Function creating the chain of noising disciplines
  formulation # Subpackage including U-MDO formulations
    core # Subpackage including the base classes
      base.py # Base class for U-MDO formulations
      base_settings.py # Base class for the settings of the U-MDO formulations
      base_sampling_settings.py # Base class for the settings of the sampling-based U-MDO formulations
      base_surrogate_settings.py # Base classes for the settings of the surrogate-based U-MDO formulations
    factory.py # Factory of U-MDO formulations
    control_variate.py # U-MDO formulation estimating statistics using Taylor-based control variates
    control_variate_settings.py # Settings for ControlVariate
    pce.py # U-MDO formulation estimating statistics using polynomial chaos expansions (PCE)
    pce_settings.py # Settings for PCE
    sampling.py # U-MDO formulation estimating statistics using Monte Carlo sampling
    sampling_settings.py # Settings for Sampling
    sequential_sampling.py # U-MDO formulation estimating statistics using sequential Monte Carlo sampling
    sequential_sampling_settings.py # Settings for SequentialSampling
    surrogate.py # U-MDO formulation estimating statistics using Monte Carlo sampling of a surrogate model
    surrogate_settings.py # Settings for Surrogate
    taylor_polynomial.py # U-MDO formulation estimating statistics using Taylor polynomials
    taylor_polynomial_settings.py # Settings for TaylorPolynomial
    _function # Subpackage of statistic estimation functions to be used with EvaluationProblem
      base.py # Base class for statistic estimation functions
      specific_u_mdo_formulation.py # Statistic estimation functions for a U-MDO formulation
      ...
    estimator # Subpackage of statistic estimators
      base.py # Base class for statistic estimators
      specific_u_mdo_formulation # The subpackage of statistic estimators associated with a specific U-MDO formulation
        base.py # The base class for statistic estimators associated with this U-MDO formulation
        mean.py # The estimator of the mean associated with this U-MDO formulation
        variance.py # The estimator of the variance associated with this U-MDO formulation
        ...
      ...
  scenario # Subpackage including scenarios using U-MDO formulations
    base.py # Base scenario using a U-MDO formulation
    evaluation.py # Scenario evaluating statistics over the design space with a DOE
    mdo.py # Scenario solving a U-MDO problem with an optimizer or a DOE
```

## Class diagram

A `BaseUScenario` is a mixin
adapting the API of an `EvaluationScenario`
to the definition of the uncertain space, statistics and the associated estimation techniques;
`UMDOScenario` derives from both `BaseUScenario` and `MDOScenario`
and `UEvaluationScenario` from both `BaseUScenario` and `EvaluationScenario`.

As any GEMSEO scenario,
a `BaseUScenario` creates a problem over the design space,
i.e. an `OptimizationProblem` for a `UMDOScenario`
and an `EvaluationProblem` for a `UEvaluationScenario`,
and passes it to its formulation,
which is a `BaseUMDOFormulation`.
The observables are then added with the method `add_observable()`
and, in the case of a `UMDOScenario`,
the objective and constraints with the methods `add_objective()` and `add_constraint()`;
these methods take the name of the statistic to be applied to the outputs.
When uncertain design variables are defined,
the `BaseUScenario` also prepends a chain of `BaseNoiser` disciplines to the disciplines.

A `BaseUMDOFormulation` is a `BaseFormulation` made of

- the settings of a specific statistics estimation technique,
  i.e. a `BaseUMDOFormulationSettings`, e.g. `Sampling_Settings` for sampling,
- a standard `BaseMDOFormulation`, e.g. `MDF`,
  created from its settings (`MDF_Settings` by default)
  over an `EvaluationProblem` defined over the uncertain space,
  i.e. a `RandomSpace`;
  the outputs of the objective, constraints and observables
  are observables of this `EvaluationProblem`,
- optionally, an auxiliary `BaseMDOFormulation`
  whose functions are differentiable with respect to the uncertain variables
  (see `_use_auxiliary_mdo_formulation`).

The standard `BaseMDOFormulation` is in charge to define the multidisciplinary process
for a specific design value and a specific uncertainty value
while the estimation technique is in charge to

1. sample this multidisciplinary process over the uncertain space,
2. estimate the statistics by means of `BaseStatisticFunction`s
   which are particular `ArrayFunction`s
   attached to the problem of the `BaseUMDOFormulation`.

A `BaseStatisticFunction` relies on a basic functor, called
[BaseStatisticEstimator][gemseo_umdo.formulation.estimator.base.BaseStatisticEstimator].

So,
adding a new U-MDO formulation `Foo` implies to

- subclass `BaseUMDOFormulation` to `Foo`,
  whose constructor has the signature
  `(problem, disciplines, settings=None, *, uncertain_space, mdo_formulation_settings=None)`,
- subclass `BaseUMDOFormulationSettings` to `Foo_Settings`
  (the naming convention `Foo_Settings` binds the settings to `Foo`),
- subclass `BaseStatisticFunction` to `StatisticFunctionForFoo`,
- subclass
  [BaseStatisticEstimator][gemseo_umdo.formulation.estimator.base.BaseStatisticEstimator]`[T]`
  to `BaseFooEstimator[T]`,
  generic in the type `T` of the settings of the statistic,
- subclass `BaseFooEstimator` to `Mean`, `Variance`, etc.,
  e.g. `class Margin(BaseFooEstimator[Margin_Settings])`,
  whose constructors take the settings of the statistic as argument `settings`,
  stored in `_settings`
  (the settings of a statistic `Bar` are defined in `statistic/settings/bar.py`,
  deriving from `BaseStatisticSettings` of `statistic/settings/core/base.py`;
  their `make_conservative` method makes them conservative
  for an objective or a constraint),
- set `Foo._statistic_function_class` to `StatisticFunctionForFoo` at class level
  and `Foo._statistic_factory` to a factory of the `BaseFooEstimator` subclasses
  at class level,
  unless the choice depends on the settings,
  in which case set it in `Foo.__init__` before calling `super().__init__`
  (as `Sampling` does to estimate the statistics iteratively or in one go).

``` mermaid
classDiagram

   BaseUScenario <|-- UMDOScenario
   MDOScenario <|-- UMDOScenario
   BaseUScenario <|-- UEvaluationScenario
   EvaluationScenario <|-- UEvaluationScenario

   class UMDOScenario {
    +add_objective()
    +add_constraint()
   }

   class BaseUScenario {
    +add_observable()
    +available_statistics
    +formulation_name
    +mdo_formulation
    +uncertain_space
   }

   BaseUScenario *-- BaseUMDOFormulation
   BaseUScenario "1" *-- "n" BaseNoiser
   BaseNoiser --|> Discipline
   BaseFormulation <|-- BaseUMDOFormulation
   BaseFormulation <|-- BaseMDOFormulation
   BaseUMDOFormulation o-- BaseMDOFormulation: MDO formulation(s)

   class BaseUMDOFormulation {
     +add_constraint()
     +add_observable()
     +auxiliary_mdo_formulation
     +available_statistics
     +create_constraint()
     +create_objective()
     +get_top_level_disciplines()
     +input_data_to_output_data
     +mdo_formulation
     +name
     +uncertain_space
     +update_top_level_disciplines()
   }

   BaseUMDOFormulation *-- OptimizationProblem: over the design space
   OptimizationProblem "1" o-- "n" BaseStatisticFunction
   BaseMDOFormulation *-- EvaluationProblem: over the uncertain space
   EvaluationProblem o-- RandomSpace
   BaseUMDOFormulation o-- RandomSpace: uncertain space
   BaseUMDOFormulation "1" --> "n" BaseStatisticFunction
   BaseStatisticFunction *-- BaseStatisticEstimator

   BaseUMDOFormulation <|-- Sampling
   ArrayFunction <|-- BaseStatisticFunction
   BaseStatisticFunction <|-- StatisticFunctionForSampling
   Sampling "1" --> "n" StatisticFunctionForSampling
   StatisticFunctionForSampling *-- BaseIterativeSamplingEstimator
   BaseStatisticEstimator <|-- BaseIterativeSamplingEstimator
   BaseIterativeSamplingEstimator <|-- BaseCentralMoment
   BaseCentralMoment <|-- Mean

   BaseUMDOFormulation *-- BaseUMDOFormulationSettings
   BaseFormulationSettings <|-- BaseUMDOFormulationSettings

   <<mixin>> BaseUScenario
   <<abstract>> BaseFormulation
   <<abstract>> BaseMDOFormulation
   <<abstract>> BaseUMDOFormulation
   <<abstract>> BaseStatisticFunction
   <<abstract>> BaseStatisticEstimator
   <<abstract>> BaseIterativeSamplingEstimator
   <<abstract>> BaseCentralMoment
   <<abstract>> BaseNoiser

   namespace Example {
    class Sampling
    class StatisticFunctionForSampling
    class BaseIterativeSamplingEstimator
    class BaseCentralMoment
    class Mean
   }

   namespace gemseo {
     class ArrayFunction
     class BaseFormulation
     class BaseFormulationSettings
     class BaseMDOFormulation
     class Discipline
     class EvaluationProblem
     class MDOScenario
     class OptimizationProblem
     class RandomSpace
   }
```
