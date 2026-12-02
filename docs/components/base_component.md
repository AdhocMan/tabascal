# Base Component Class

Every model component derives from {class}`~tabascal.components.Component`. A model is the list of components in `model.components`; each one reads named arrays from a shared state dictionary and writes its own, and the last one writes `vis_obs`, the prediction compared with the data.

## What a component declares

Declared on the class, so that a component list can be checked before anything is set up:

* `Config` — a pydantic model of the component's configuration keys. Unknown keys are rejected by name.
* `required_inputs` — the state keys the component reads, with their shapes.
* `output_shapes` — the state keys it writes. A key it both reads and writes is accumulated into, as the astronomical visibility components do with `vis_ast`.
* `parameter_shapes` — the free parameters it fits.
* `requires_double` — set on components that only work in double precision; the run refuses them under `model.precision: single` before it starts.

The declarations are what lets a list that leaves a component out, or gives the right ones in the wrong order, be rejected by name, saying which key is missing and which component produces it.

## What a component implements

* `setup(tab_config)` — reads the observation and its own configuration and prepares everything the forward pass needs: initial parameters, prior scales, constant arrays. An error here is re-raised naming the component, with the original as its cause.
* `build_forward()` — returns `forward(params, state, constants) -> state`, the differentiable map the optimiser runs on every step.
* `build_constants()` — optional: arrays that do not change during the forward pass, stored once under the component's prefix.
* `build_set_params()` — optional: the map from the fitted (whitened) parameters to the ones `forward` uses, where the two differ.
* `resolved_options()` — optional: the concrete values setup chose for options given as `auto` or `data`, recorded in the run's saved config.

See {doc}`../api/base_component` for the full interface.
