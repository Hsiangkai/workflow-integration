# Workflow Integration — Project Plan

## Overview

`mlrun.py` is a command-line tool that orchestrates an end-to-end compiler workflow:
**Build → Run → Analyze**.  It is designed around IREE but is generic enough
to host any compiler toolchain.

---

## Architecture

```
mlrun.py               Entry point (executes from any directory)
mlrun/
  cli.py               Argument parsing + subcommand dispatch
  config/loader.py     YAML config loading; discovers configs from config/
  build/builder.py     Step-based build engine (git_clone, cmake, script)
  run/runner.py        Pipeline-based run engine; saves to workspace
  analyze/analyzer.py  Metric parsing, comparison, report generation
  workspace/workspace.py  Hierarchical storage: target/run_config/test_case
  utils/shell.py       Shell execution, environment handling
config/
  build/   *.yaml      Build configurations (one per toolchain variant)
  run/     *.yaml      Run configurations (one per compiler option set)
  report/  *.yaml      Report configurations (metric selection, format)
examples/iree/         Sample MLIR inputs (matmul, conv2d, simple_add)
workspace/             Default output root (created under CWD at runtime)
tests/                 pytest unit tests (mocked shell, tmp workspaces)
completions/           Shell completion scripts (_mlrun for zsh)
```

---

## Workflow Stages

### 1. Build (`mlrun.py build`)

Reads a YAML from `config/build/`.  Steps execute in order:

| Step type  | What it does |
|------------|-------------|
| `git_clone` | Clone a repo (skip if dest exists) |
| `cmake`    | `cmake` configure then `cmake --build` |
| `script`   | Run an arbitrary script with args |

Example IREE build:
```
mlrun.py build --build-config iree-cpu --jobs 16
```

### 2. Run (`mlrun.py run`)

Reads a YAML from `config/run/`.  Each test case may specify a **pipeline**
— an ordered list of stages (e.g. compile then benchmark).  Template
variables (`{source}`, `{backend}`, `{outputs_dir}`, …) are substituted
per test case.

IREE two-stage pipeline:
1. `iree-compile` → `.vmfb` artifact in `outputs/`
2. `iree-benchmark-module` → `benchmark.json` in `outputs/`

Workspace layout created per run:
```
workspace/<target>/<run_config>/<test_case>/
  logs/run.log
  outputs/
    <test_case>.vmfb
    benchmark.json
  run_meta.json
```

Example:
```
mlrun.py run --run-config matmul-llvmcpu --target local-task
```

### 3. Report (`mlrun.py report`)

Reads benchmark outputs from the workspace, parses metrics, compares
multiple run configs, and renders Markdown or CSV.

```
mlrun.py report --run-configs matmul-llvmcpu conv2d-llvmcpu \
                --target local-task --out report.md
```

---

## Workspace

Controlled by `--workspace DIR` (global flag).  Default: `./workspace`
relative to the **current working directory** at invocation time.

Hierarchy:
```
workspace/
  <target>/           e.g. local-task, vulkan, pixel9-pro
    <run_config>/     e.g. matmul-llvmcpu, conv2d-vulkan
      <test_case>/    e.g. matmul-128x128, conv2d-3x3
        run_meta.json
        logs/
        outputs/
```

This allows side-by-side comparison of:
- Different targets (CPU vs GPU vs device)
- Different run configs (backend flags, optimization levels)
- Different test cases (model architectures)

---

## IREE Example

IREE (Intermediate Representation Execution Environment) compiles ML
models to efficient native code.  The integrated workflow:

1. **Build** `iree-compile` + `iree-benchmark-module` from source via CMake.
2. **Compile** MLIR models to `.vmfb` bytecode for a chosen backend
   (`llvm-cpu`, `vulkan-spirv`, `cuda`).
3. **Benchmark** the compiled module and record JSON timing results.
4. **Compare** benchmark results across configs / targets in a report.

---

## Shell Completion

Tab completion is provided via `argcomplete`.  After activating the
virtual environment, run:
```
source setup.sh          # creates .venv and registers completion
```
Or manually:
```
eval "$(register-python-argcomplete mlrun.py)"
```
A standalone zsh completion script (`completions/_mlrun`) is also provided
for use without `argcomplete`.

---

## Testing

```
source .venv/bin/activate
pytest tests/ -v
```

All shell commands are mocked so tests run without IREE installed.

---

## Roadmap

- [ ] `mlrun.py workspace list` — list all runs with metadata
- [ ] `mlrun.py workspace clean` — bulk clean runs matching a pattern
- [ ] Disassembly analysis (llvm-objdump on `.vmfb` ELF blobs)
- [ ] HTML report output
- [ ] Remote target support (ADB for Android, SSH for FPGA)
- [ ] Parallel test case execution
- [ ] CI integration (GitHub Actions workflow template)
