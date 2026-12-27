# Workflow Assistant Walk and Run buttons

## Intent and why

Workflow Assistant currently makes the user open each step's tool, do the work and press Mark Complete. The top right needs two clear choices: **Walk**, the existing step-by-step mini runner, and **Run**, a new button that applies every step it can headlessly and stops only where a tool needs the user. Walk keeps the manual pace; Run removes the click-per-step walk without hiding a manual step.

## Goals

- **Walk** keeps today's behaviour: it opens the compact mini runner, one step at a time, with Open Step and Mark Complete.
- **Run** applies every headless step in workflow order to the active image in one press.
- Each applied step is ticked ✓ as it finishes.
- At the first step without a headless run, Run opens that step's tool, selects it and stops. The next Run press treats that step as finished and continues.
- A final summary says how many steps ran, where it stopped and why.

## Non-goals

- No new headless executor for tools that lack one.
- No change to the mini runner itself or to Function Bundles; only the button that opens the mini runner is renamed Walk.
- No background thread. Run runs on the UI thread like Apply to Active View and pumps events between steps.

## Anti-goals

- Silently skipping a step or leaving the image half-edited without saying so.
- Applying a tool the user did not put in the workflow.
- Losing the workflow's presets or its choice alternatives.

## Constraints

- Workflow steps store `command_id` and preset in the same shape Function Bundle steps use.
- `MainWindow._handle_command_drop(payload, target_sw)` is the app's existing headless dispatcher. It applies a step to one view and opens a new view when a tool hands one on.
- Some tools have no headless branch (Selective Color, Add Stars). Those must stop the run.
- Dialogs are often non-modal, so Go cannot wait for a tool window to close.

## Approaches

1. **Reuse the drop dispatcher with a small headless-support check.** Chosen. It is the same path Function Bundle uses, so presets and view hand-off behave the same.
2. **Call `ops.command_runner.run_command` only.** Covers the spec'd tools but misses the dispatch-only tools such as Crop, Pixel Math and RC-Astro, and loses the process console behaviour.
3. **Drive the mini runner by opening each tool and waiting for its window.** Fragile: most tool windows are non-modal and may stay open, so "finished" cannot be detected.

## Design

The existing `btn_run_mini` text changes from **Run Workflow** to **Walk**, and its tooltip says it opens the compact step-by-step runner. `WorkflowDialog` gains `btn_go = QPushButton("Run")` in the same top row, with a tooltip that says it runs every step it can and stops where you are needed.

On a Run press:

1. `sync_steps_from_ui()`. Refuse with a message when the workflow has no steps.
2. Resolve the target subwindow from `main.mdi.activeSubWindow()`. With no image, warn and stop.
3. Walk `_ordered_items()` in list order, skipping steps already ✓. A choice row runs its first child action and ticks the choice title; notes, splits and merges are ticked without running.
4. Before each action, ask `_workflow_step_headless(cid)`: true when `ops.commands.get_spec(cid)` has an executor, when the id is a migrated `TOOLS` core, or when it is in a short set of dispatch-only headless ids (Crop, Pixel Math, RC-Astro, Signature Insert, Star Alignment, FX, Create Mask, Unwarp, RGB Extract, Cosmetic Correction). Unknown ids count as unsupported.
5. Supported: build `{"command_id": cid, "preset": preset}` and call `function_bundle.run_bundle_step(main, payload, target_sw)`, which returns the view the next step should use. Tick the step and pump events.
6. Unsupported: select the step, open it with the existing Open Step path, remember its id in `_go_pending_id` and stop with a message. On the next Go press, if that id is still incomplete, tick it and continue after it.
7. When a step fails, stop, leave it unticked and report. At the end, re-enable the button and show a short summary.

The Run button is disabled while it runs. `_go_pending_id` is session state and is cleared by Reset Progress. The help page describes Walk as the manual runner and Run as the automatic one.

## Left to the builder

- Exact wording of the confirmation and summary messages.
- Whether the support set should move to `ops/commands.py` later when those tools gain specs.
