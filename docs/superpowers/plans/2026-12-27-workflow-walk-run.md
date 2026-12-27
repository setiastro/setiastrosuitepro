# Workflow Walk and Run Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rename the Workflow Assistant's mini-runner button to Walk and add a Run button that auto-applies every headless step, stopping only where a tool needs the user.

**Architecture:** Reuse `function_bundle.run_bundle_step`, which sends each step through `MainWindow._handle_command_drop(payload, target_sw)` and returns the view the next step should use. A small support predicate decides whether a command has a headless path before it runs. Run walks the lane lists in order, ticks each finished step and remembers the one manual step it stopped at, so the next press continues after it.

**Tech Stack:** Python 3, PyQt6, setiastro.saspro work flow modules.

**Spec:** `docs/superpowers/specs/2026-12-27-workflow-go-design.md`

## Global Constraints

- No Oxford comma and no em dash in prose, tooltips, messages or help text.
- Do not add comments unless the surrounding code needs them.
- Do not commit unless the user asks.
- Keep the existing mini runner behaviour.

## Review Focus

- A workflow with no steps must not crash Run.
- No active image must produce a readable message, not a traceback.
- A choice with no children must stop safely rather than run nothing silently.
- An unsupported step must stop Run before ticking it, and the next press must tick it and continue.
- Completed steps must be skipped so a resumed Run does not apply them twice.

---

### Task 1: Headless support predicate

**Files:**
- Modify: `src/setiastro/saspro/workflows.py` (module level near `open_workflow_command`)

**Interfaces:**
- Produces: `_workflow_step_headless(command_id: str) -> bool`
- Produces: `_HEADLESS_DISPATCH_IDS: frozenset[str]`

- [ ] **Step 1: Add the set and predicate**

Add a frozenset of ids the main window applies headlessly without a `CommandSpec` or `ToolSpec` (`crop`, `pixel_math`, `rcastro`, `signature_insert`, `star_align`, `fx`, `create_mask`, `unwarp`, `rgb_extract`, `cosmetic_correction`, `geom_rotate_any`, `geom_resize_canvas`). The predicate normalises the id, returns true for that set, true when `ops.commands.get_spec(cid)` has `import_path` plus `callable_name` or `headless_method`, true when the id is in `ops.tool_registry.TOOLS` after importing `tool_cores`, else false. Every import is lazy and wrapped in `try/except`.

- [ ] **Step 2: Verify import**

Run: `.venv/bin/python -c "import setiastro.saspro.workflows"`
Expected: no output, exit 0.

### Task 2: Walk and Run buttons

**Files:**
- Modify: `src/setiastro/saspro/workflows.py:1999-2012`

**Interfaces:**
- Consumes: `_run_workflow_all` from Task 3 (bound at build time).
- Produces: `self.btn_run_mini` labelled Walk; `self.btn_go` labelled Run.

- [ ] **Step 1: Rename the existing button**

Set `self.btn_run_mini` text to `self.tr("Walk")` and update its status tip and tooltip to describe the compact step-by-step runner.

- [ ] **Step 2: Add the Run button**

Create `self.btn_go = QPushButton(self.tr("Run"), self)`, a status tip and a tooltip that says it runs every step it can, ticks each one and stops where the user is needed. Connect `clicked` to `self._run_workflow_all`. Add it to the top row after `btn_run_mini`, with a small spacing.

- [ ] **Step 3: Verify import**

Run: `.venv/bin/python -c "import setiastro.saspro.workflows"`
Expected: no output, exit 0.

### Task 3: Run implementation

**Files:**
- Modify: `src/setiastro/saspro/workflows.py` in `WorkflowDialog`, next to `_open_mini_runner`
- Modify: `src/setiastro/saspro/workflows.py` `_reset_progress` to clear `_go_pending_id`

**Interfaces:**
- Consumes: `_workflow_step_headless` from Task 1.
- Consumes: `function_bundle.run_bundle_step(mw, st, sw)`.
- Produces: `WorkflowDialog._run_workflow_all(self) -> None`.

- [ ] **Step 1: Implement the method**

`_run_workflow_all` calls `sync_steps_from_ui`, refuses an empty workflow and a missing active subwindow with a message, then handles a pending id from the previous stop by ticking it when it is still incomplete. It builds entries from `_ordered_items`, collapsing a choice to its first child action and skipping later children. Each entry is either an action payload, a choice with no child (stop), or a marker to tick. Completed entries are skipped. Supported actions run through `run_bundle_step`, then `mark_group_complete` ticks the entry and `_refresh_step_visuals` plus `QApplication.processEvents` update the UI. An unsupported action selects the entry, opens it through `_run_selected_step`, stores its id in `_go_pending_id` and stops with a message. Failures stop and report. A `finally` block restores the cursor, enables the button and calls `_autosave_session`. Ends with a short summary of how many steps ran.

- [ ] **Step 2: Clear the pending id on reset**

In `_reset_progress`, set `self._go_pending_id = ""` alongside the completion flags.

- [ ] **Step 3: Verify import**

Run: `.venv/bin/python -c "import setiastro.saspro.workflows"`
Expected: no output, exit 0.

### Task 4: Help page

**Files:**
- Modify: `src/setiastro/saspro/docs/workflow_assistant.html:53` and the running-steps section

- [ ] **Step 1: Update the button description**

Replace the Run Workflow wording with Walk, describe the mini runner as step-by-step, and add Run as the automatic path that applies headless steps, ticks each one and stops at a tool that needs the user.

- [ ] **Step 2: Verify the page still parses**

Run: `.venv/bin/python -c "from html.parser import HTMLParser; HTMLParser().feed(open('src/setiastro/saspro/docs/workflow_assistant.html', encoding='utf-8').read())"`
Expected: no output, exit 0.

### Task 5: End-to-end smoke check

**Files:**
- Modify: none

- [ ] **Step 1: Compile the touched module**

Run: `.venv/bin/python -m py_compile src/setiastro/saspro/workflows.py`
Expected: exit 0, no output.

- [ ] **Step 2: Check the predicate on real ids**

Run a short script that calls `_workflow_step_headless` for `stat_stretch`, `crop`, `selective_color` and `add_stars`, expecting true, true, false, false.

- [ ] **Step 3: Confirm the buttons exist**

Use `grep` to confirm `self.tr("Walk")`, `self.tr("Run")`, `btn_go` and `_run_workflow_all` are present once each in `workflows.py`.
