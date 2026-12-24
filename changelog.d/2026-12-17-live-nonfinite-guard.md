### FIXED — the live route refuses a `nan` / `inf` argument with `BridgeError` before openseespy sees it, instead of letting the engine end the Python process (#1356 follow-up)

#1356 gave the Tcl and py deck emitters a non-finite guard, but the live
emitter had none, and openseespy does not check either: it hands the value
to the engine. A `model.h5` replay of a Fiber section (#3442) passed the
writer's NaN padding to `patch circ`, and `OpenSeesModel.build("live")` on
the Ladruno build ended the Python process with exit 127 and no exception.

Every call the live emitter makes to openseespy now passes through the
guard, in the same proxy that already coerces numpy scalars. A non-finite
float raises `BridgeError` naming the call and the argument's 0-based
position, worded as the py deck's refusal:
`ops.patch('circ', ...): argument 10 is nan; ...`. The guard checks Python
floats, numpy scalars and 0-d arrays, and the items of a list or tuple
argument, which openseespy reads item by item. Two checks run early, as
the decks' do: `step_hook_ramp` refuses a non-finite target or
`n_steps_to_full` when it is registered, not at the first `analyze` step,
and `analyze(strategy=...)` refuses a non-finite argument in any ladder
rung before the loop starts, not when an increment escalates to that rung.

The check costs one float subtraction per float argument. A live `run()`
of a 9,261-brick box took the same time as before, within run-to-run noise.
