# OpenSkydive

OpenSkydive is an open-source alternative to OpenAI Skydive for the Mac. You choose the language model and can run Dexter yourself. The goal is to let you work with a computer by talking through a task as you watch it happen.

You often know enough to start before you know how you want the result to look. Seeing the first few actions helps you decide what to say next. If the agent waits for silence, you lose that feedback. If every correction cancels the work in progress, you have to stop talking to get anything done.

## What it feels like

Open a drawing app and tap the right Option key. Here is one possible sequence while you keep talking.

| What you say | What the agent works out | What happens on screen |
| --- | --- | --- |
| “I need two boxes.” | It can start with the shapes. | The floating panel shows that the agent is working. |
| “One green, one red.” | A second request adds colors while the first is still running. | The first drawing actions arrive and Dexter starts dragging. |
| “The first one should say Alice.” | The agent can add a label to the existing plan. | Dexter keeps drawing the boxes. |
| “Second one should say Bob.” | The agent prepares the next label. | You see the action list change as steps start and finish. |
| “Actually, make the left one yellow.” | The agent checks how far the coloring has progressed. | The same two boxes end up yellow and red, labeled Alice and Bob. |

Listening and working have separate indicators because both can happen at once. The optional action list shows what Dexter is doing and what comes next. You can also type into the panel to steer the same task.

## What runs at the same time

OpenSkydive takes the planning loop from Steel Agent and pairs it with Dexter's public Python client. That keeps the app independent of private Steelman packages. The language model decides what needs to happen. Dexter handles the fast interaction with the screen that a gesture like dragging requires.

Paths below start at `src/open_skydive/`.

### Listening while the agent works

A speech backend from `voice/backends/` transcribes speech locally. Settings pick Parakeet, GigaAM or Whisper and its checkpoint. Stable punctuation lets the app send a complete sentence while you continue speaking. When you stop speaking, the app sends the remaining text. This gives the model a useful unit of speech without starting a request for every partial transcript.

In `app.py`, the panel, tray and Mac interface run on the main thread. The active task runs its own asyncio loop on another thread. Instructions enter through an inbox and task events return through Qt signals. The conversation belongs to the app and can outlive a task.

### Planning while earlier requests are still running

New speech leaves earlier requests and Dexter running. A model request sees the conversation so far, a screenshot, Dexter's progress and a snapshot of the accepted plan. Its instruction sequence number records how much the user had said. Its plan revision records which decisions the agent had already made.

`MAX_MODEL_CALLS` limits concurrent planning requests to two by default. If both are busy when you give the labels, the next request can include both labels. The agent keeps the instructions in order without building a queue of separate requests for every sentence.

### Acting while the model is still replying

A batch is a sequence of desktop actions that Dexter can play without waiting for another planning request after every step. The planner can prepare more steps while Dexter plays the current ones.

Even the first batch can start early. In `agent/reply.py`, the parser extracts complete actions from an unfinished `submit` reply. Streaming can start on the current revision when no batch is running or held and no other request is streaming actions.

The task records each accepted action and sends only the new part of the stream. If a correction changes the plan revision, the task withholds the rest of the old stream. A broken connection cannot undo a drag that already happened.

### Watching while Dexter acts

In `agent/task.py`, `Task._play` reads desktop reports, schedules work and processes one queued model output per pass. Model callbacks queue proposals. Only the task changes the accepted plan and sends actions to Dexter. A separate watcher updates the panel.

Progress can trigger another model check. The task keeps unread results until an accepted decision accounts for them. When a batch ends, final verification can start while an earlier check is still running if a request slot is free.

## How several replies become one drawing

The plan describes outcomes. The batch describes how to reach them. Several requests may each propose drawing two boxes because none saw the others start. Executing every reply would produce extra boxes. Keeping only the newest reply could lose useful work.

In `agent/plan.py`, the task compares each proposal with the plan the model saw. Item and action identifiers tell it which work overlaps. The order in which replies arrive cannot tell it which color you asked for last.

- A late proposal can still add Bob to the right box if only the left box changed.
- A proposal to draw boxes already accounted for adds no new work.
- A queued action to color the left box green can be edited before it runs.
- If coloring has started, the agent checks the screen and plans any correction from the result.
- If two replies use different identifiers for what might be the same box, the task asks the model to match the proposals against the current plan and screen.

Only one request resolves these conflicts at a time. An old reply cannot restore green just because it arrived last. The agent can also leave the batch alone when the remaining steps still fit what you said.

## How the agent knows it is done

Dexter can report a completed drag even if the drawing app moved the wrong shape. The planner checks the screenshot against each requested outcome. For the drawing, that means checking the number of boxes, both colors and both labels.

A failed pointer action can hold later steps so typing does not land in the wrong place. The task checks that a finish reply still covers the latest instructions and plan revision. Work in progress, queued steps, held work and open approvals prevent completion.

## How you stay in control

A question pauses execution and keeps the queued steps. The agent can wait for you to finish a thought and ask when it needs a decision only you can make. An approval applies to the specific action and question that prompted it. A delayed answer cannot approve a replacement request.

The panel, notices and caption are left out of Dexter's screen capture, so neither model sees them. Every app window ignores the mouse. In `adapters/panel_mouse.py`, an event tap hands your own clicks on panel controls to the panel and lets Dexter's clicks pass to the app below.

Typing in the panel pauses the batch until focus returns. Muting turns off listening while work continues. Pressing Escape twice stops the task, releases held input and turns off listening. Late transcripts cannot restart the task.

After completion or Stop, you can say “Make them bigger” and still refer to the boxes. For long conversations, a background request summarizes older completed exchanges. It replaces only the matching history prefix, preserving corrections that arrived meanwhile. Choose New conversation from the tray while idle to clear that history.

## Finding out what happened

`session_record.py` groups activity by idle time independently of conversation history. In `tmp/sessions/` by default, follow `instruction_seq`, `call_id` and action ids in `events.jsonl` to connect speech, proposals and execution. Dexter writes what its model saw for each pointer step to `pointer_frames/<task>/<action id>/`. Recordings can include private screenshots, audio and typed text.

The drawing test in `tests/agent/test_task.py` allows five simultaneous requests to exercise all 120 reply orders. It checks the resulting action queue for one drawing without repeated drags. A live test answers a different question. Can you see useful work start while you are still talking and steer it to the result you wanted?

## Where Dexter fits

Dexter owns the session implementation, batch player and low-level Mac input. That covers pointer tries, the idle cap, the view guard, batch pauses, the settled wait, key name checks and the pointer trace. Use the editable packages from the pinned `dexter/` submodule. Change shared behavior in Dexter first, and never wrap Dexter's classes. Import Dexter only through `dexter_client` and the adapter package. An import contract in `pyproject.toml` and `tests/test_dependencies.py` enforce it.

- `desktop.py` opens and closes the session, turns planner replies into Dexter actions, and coordinates observations, approvals and pauses.
- `adapters/mac.py` handles focus, shortcuts and input monitoring. It requests Dexter permissions through the adapter. The microphone requests its own permission.

To update the pin, fetch in `dexter/` and check out the intended commit there. Run `uv sync`, `uv run pytest` and `uv run lint-imports` from the project root. Stage the pin with `git add dexter` and commit it after the checks pass.

## Working here

- Follow [setup instructions](README.md#quick-start) and [contribution rules](CONTRIBUTING.md). Check settings in `settings.py` and `.env.example`.
- Keep private Steelman packages out of the environment and imports. See the import rules in `pyproject.toml` and the dependency checks in `tests/test_dependencies.py`.
- For concurrency changes, run `uv run pytest tests/agent/test_plan.py tests/agent/test_task.py tests/test_app.py`. Check which actions reached Dexter and which inputs were released.
- A live run sends real mouse and keyboard events. Keep other work off the target screen.
- `uv run python -m open_skydive.bundle` replaces the app bundle in `~/Applications` by default. The launcher depends on this checkout and its virtual environment. It signs the app with the `OpenSkydive Local Signing` certificate from the login keychain, so macOS keeps the app's permissions across rebuilds. `uv run python -m open_skydive.signing` creates that certificate once.
