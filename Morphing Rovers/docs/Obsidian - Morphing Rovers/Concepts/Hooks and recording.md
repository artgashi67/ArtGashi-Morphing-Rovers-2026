---
type: "concept"
tags: ["rovers/concept"]
---

# Hooks and recording

[[00 - Start here|Project home]]


## When does a hook run?
Registering a hook attaches a callback to a module.
- A forward pre-hook sees inputs before that module runs.
- A forward hook sees its inputs and output after it runs.

399 recorded calls meant 399 controller calls during one journey, not 399 epochs.

## Recording features
The all-scenario collector puts a pre-hook on `controller.output`.
Its input is already the 40-feature vector.

`.detach().clone()` keeps an independent snapshot without a gradient connection.

## Replacing a command
The teacher diagnostic puts a forward hook on the full controller.
It keeps the mode request and memory, returning the teacher's steering value.
That is the steering value the diagnostic simulation actually uses.

## Removing the hook
```python
hook = module.register_forward_pre_hook(callback)
try:
    run_simulation()
finally:
    hook.remove()
```

The callback is removed even if simulation fails. Recorded examples remain.

Examples: [[09 - Predictive teacher validation]] and [[10 - All-scenario imitation]].
