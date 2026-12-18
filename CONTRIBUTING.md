# Contributing

## Workflow

- Branching: `main` is stable
- Work branches off `main` and merges back to `main`. Default PR base is `main`.
- CI runs on every PR and every push to `main`. It runs ruff, the import contracts and the tests on a macOS runner.
- Merge into `main` only what's certain to be reused and stable. Throwaway scripts stay in `tmp/`, uncommitted.

### Guidelines for agents

If you are a coding agent:

- You are not allowed to edit CLAUDE.md, AGENTS.md, CONTRIBUTING.md, CI and pre-commit checks unless explicitly authorized by the user.
- Multiple pre-commit and CI checks are in place to ensure code quality. When encountering a check, find the root cause or design issue behind the problem and solve it, not band-aid it.
- Follow this change workflow:
  1. Prepare the changes.
  2. Run the local tests.
  3. Continue once the tests pass or the work reaches a stable state.
  4. Create the PR and prefill the description according to the PR template.
  5. Read the CI result and the whole discussion on the PR. Look for core design flaws and fix those, not band-aids.
  6. Resolve the comments. A change is done only when CI passes all checks.
- Prefer to work in git worktrees. `cp` the core `.env` into the worktree, override there.
- After every substantive change to source files, run `uv run pre-commit run --files <touched files>` and fix what it reports before the next change.
- When a reviewer demonstrates a probe that breaks your changes, turn that probe into a unit test, then fix.

## Code guidelines

- Dataclasses over nameless dicts and named tuples
- No inline imports, all imports at the top of file. Exception: a CLI entry point may use a plain inline `import` to defer a heavy stack (lerobot/torch/transformers) past the point where it would otherwise tax every invocation, including `--help`.
- Separate read-only queries from state-changing commands. Commands may return their result.
- `None` over empty sentinels.
- Enums over magic strings.
- If it doesn't use `self`, it must be a function not a method.
- CLIs use `click`.
- Progress bars via `from gui_vla.progress import tqdm` (never bare tqdm).
- Functions: names must start with a verb and reveal intent. Good examples: `require_non_blank`, `validate_dagger_dims_match_state_dim`, and `configure_log_levels`. Keep one level of abstraction per function, use a top-to-bottom narrative (caller above callee), prefer few params (0-2 ideal), and avoid boolean flag args and side effects.
- Classes: small and single-responsibility
- Boy Scout Rule: leave the code better than you encountered it. If you find a code smell, fix it right away, don't build on top of it.
- Consistency over local optimum: don't introduce a second tool/lib where one is established.
- Logic must exist in one place only and all consumers must use it. Example: inference.
- All samples we train the model on must have predictable targets. Predictable means: given the frames, past action history and instruction, it's possible to predict the target actions. Example when it's impossible: instructions too unclear. Another example when impossible: target is on another screen which has not been shown yet.
- The train config file can be read top to bottom to understand everything about a train run.
- True frame and action times, if they exist in a dataset, are the source of truth. Timelines must be preserved as close to original as possible.
- Never silently truncate prompts or other text that might make a sample unlearnable. If you need to truncate something like past event history, drop oldest-first.
- Backwards compat is optional. No shims or legacy paths at correctness's expense.
- Docs describe what is there, never what isn't — no historical narration, no naming removed features.
- Each filename should be a noun clearly stating what this file contains. Good example: `datasets/canonical/read.py` – code for reading a canonical dataset. Bad example: `training/gradients.py` – no idea what this does.
- Each file should contain only logic covering one concern. Preferably one entrypoint (main function or class) and supporting private helpers.

## Design guidelines

### File structure

The source tree must explain the system before a reader opens a file. Use package-by-component organization, then divide each component by cohesive responsibility. Assign every concept one natural owner.

A component is a part of the running system with its own responsibility and dependency boundary, such as `server`, `client`, `harness`, or `pod`. A concern is behavior and state that change together under one owner. A type, helper, algorithm step, or framework mechanism is not a concern.

Use responsibility-driven design: decide what each component, file, and object must know and do before deciding how to implement it. Apply simple design: make behavior work, keep logic in one place, reveal intent, and use the fewest useful files, classes, and functions. Passing tests is necessary but does not prove that the design is good.

### Design before implementation

For every non-trivial feature, extraction, or refactor, the plan must start with:

- The final source tree.
- The key entities and the relationships between them.
- The allowed dependency directions between components.
- One sentence per added or changed file: `<file> owns <responsibility>`.
- The reason each new abstraction must exist now.

Do not implement a plan that cannot give every concept one owner. Preserve required behavior, then design the destination around its own components and responsibilities.

### Ownership

- Put behavior on the object that owns the state or knowledge needed for that behavior. Derived state and display text are properties of that object.
- Use a class for state with a lifecycle or related behavior. Use functions for stateless transformations and ordered process stages.
- Keep private request types and helpers beside the public entrypoint they support. Do not create a file for each type or helper.
- Give a module its own file when it represents a stable concern that callers can name and find. Merge a module when its contents only support one owner elsewhere.
- File size is a review signal, not a design boundary. When a file must split, split independent concerns instead of slicing one concern by symbol kind or line count.
- Put a concept in `common` only when multiple peer components need the same concept and neither can own it without reversing an allowed dependency. `common` must not import an owning component.
- Add an interface, protocol, base class, factory, or adapter only when current implementations vary or a real dependency boundary requires it. One implementation uses a concrete class or function.
- Do not replace concrete collaborators with a dataclass or object containing generic `Callable` fields. The object that owns the operation exposes the method.
- Names such as `services`, `manager`, `adapter`, `types`, `helpers`, `runtime`, and `utils` do not establish ownership. Use them only when one precise sentence can state the contained concern.
- Do not extract merely similar concepts. Share only when the meaning and behavior are the same and the shared concept has a natural owner.

### Example: live inference server

Good:

```text
src/
  server/
    config.py
    inference_server.py
    api.py
    lifecycle.py
    cli.py
    mock_server.py
  pod/
    config.py
    lifecycle.py
    status.py
  common/
    protocol.py
```

- `inference_server.py` owns model inference state, scheduling, and private execution snapshots.
- `api.py` owns the network endpoint and one connection's session actor.
- `lifecycle.py` owns remote server start, probe, status, and stop. `ServerStatus` owns its derived state and display text.
- `config.py` owns server settings and their parsing.
- `cli.py` owns command-line commands and composes the server entrypoint.
- `mock_server.py` owns the local mock implementation.
- `pod` is separate because pod provisioning exists independently of the inference server and has its own lifecycle.
- `pod/status.py` owns the public pod state used by pod commands and server lifecycle code.
- `common.protocol` owns the wire contract because both client and server use the exact same messages.

Bad:

```text
server/
  types.py
  latency.py
  url.py
  services.py
  runtime.py
  pod/server.py
```

This tree groups code by symbol shape, helper count, or vague mechanism. It separates private inference details from inference, hides concrete owners behind a callable bag, and mixes pod ownership into the server.

### Example: state and behavior

Good: `ServerStatus.state` and `ServerStatus.line` derive values from one status object. `ServerLifecycle.start()`, `status()`, and `stop()` operate on one lifecycle and its dependencies.

Bad: free functions named `server_state(status)`, `server_line(status)`, and `start_server(...)` scattered across unrelated modules while no object owns the server lifecycle.

### Example: staged conversion

Converting recorded Krysa sessions uses `KrysaSession` to own the source format, paths, and session states. `convert.py` owns the ordered conversion process, with one public function calling private stage functions from top to bottom. A class owns the stateful source concept; functions express the stateless process.

### Whole-tree review

Before declaring the work complete, inspect every file in each changed component, not only the diff. Check that:

- Every concept has one owner.
- Every file is required and cannot merge into its owner without mixing independent concerns.
- Every function, class, constant, and type is in the file that owns it.
- Peer components do not reimplement the same concept or import each other's internals.
- No abstraction exists only to make the code look extensible.
- The tests mirror source ownership and enforce important dependency boundaries.

## Test guidelines

- Readable top to bottom as test, example and documentation.
- Tests never make network requests. Stub model, tokenizer and hub loads with local stand-ins or committed fixtures.
- Tests never depend on machine load. Run setup reads in process or cap the worker pool, so a test takes the same time on a busy machine.
- Must always have this structure: test-specific setup, code under test, assertions.
- One assertion per thought. Tests can have multiple assertions.
- One test file per conceptual part being tested.
- Fixtures only for boilerplate and reusable setup/teardown logic.
- For tests its more important to be readable than short, so duplication is acceptable.
- There must be both positive and negative tests: assert what should work does work, and what should fail does fail loud.
- Test structure should mimic the code structure. For example, tests for `gui_vla/data/timeline` go to `tests/test_data/test_timeline`.
- Prefer tests with real fixtures over synthetics and mocks. Testing a dataset conversion? Just store a tiny bit of that dataset in test fixtures and run the logic on that.
- Test public methods first, prefer integration-like tests. Only test helpers and intermediate logic when the logic is non-trivial and very important (e.g. coorginate conversion helpers must be tested separately, dir listing helpers not).
