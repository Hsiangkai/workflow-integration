# mlrun — Compiler Workflow Integration Tool

A command-line tool that orchestrates an end-to-end ML compiler workflow:
**Build → Run → Analyze**.

Designed around [IREE](https://github.com/iree-org/iree) but extensible to any compiler toolchain via YAML configuration.

---

## Quick Start

```bash
# Set up the virtual environment and shell completion (one-time)
bash setup.sh

# Build IREE tools from source
./mlrun.py build --build-config iree-cpu --jobs 16

# Compile and benchmark an ML model
./mlrun.py run --run-config default --target local-task

# Compare performance across optimization levels
./mlrun.py run --run-config matmul-O0
./mlrun.py run --run-config matmul-O2
./mlrun.py run --run-config matmul-O3-simd
./mlrun.py report --run-configs matmul-O0 matmul-O2 matmul-O3-simd \
                  --target local-task --out report.md
```

---

## Commands

### `build` — Build tools from source

```
mlrun.py build [--build-config NAME] [--targets TARGET ...] [--jobs N]
               [--git-url URL] [--git-branch BRANCH] [--git-commit SHA]
               [--no-clone] [--clean] [--verbose]
```

Reads a YAML from `config/build/` and executes steps in order:
`git_clone` → `cmake` configure → `cmake --build`.

**Git source overrides** (applied to the first clone step):

| Flag | Effect |
|------|--------|
| `--git-url URL` | Use a fork or mirror instead of the default URL |
| `--git-branch BRANCH` | Check out a different branch or tag |
| `--git-commit SHA` | Pin to a specific commit after cloning |
| `--no-clone` | Skip the clone step (use existing source directory) |

Source URLs can also be centralised in `mlrun.yaml` (see [Project Config](#project-config-mlrunyaml)).

**Example:**
```bash
mlrun.py build --build-config iree-cpu --targets iree-compile --jobs 32
mlrun.py build --build-config iree-cpu --git-url https://github.com/myfork/iree.git \
               --git-branch my-feature
```

---

### `run` — Compile and benchmark ML models

```
mlrun.py run [--run-config NAME] [--targets TEST_CASE ...]
             [--target DEVICE] [--source FILE]
             [--clean] [--clean-data] [--verbose]
```

Reads a YAML from `config/run/` and executes each test case's **pipeline** — an ordered list of stages (e.g. compile then benchmark).  Results are saved to the [workspace](#workspace).

**Targets (devices):**

| Device | Description |
|--------|-------------|
| `local-task` | CPU via IREE task scheduler (default) |
| `local-sync` | CPU synchronous execution |
| `vulkan` | GPU via Vulkan |
| `cuda` | GPU via CUDA |

**Example:**
```bash
mlrun.py run --run-config matmul-llvmcpu --target local-task
mlrun.py run --run-config matmul-vulkan  --target vulkan
```

---

### `report` — Generate performance comparison reports

```
mlrun.py report --run-configs CONFIG [CONFIG ...]
                [--report-config NAME] [--target DEVICE]
                [--raw-data] [--out FILE] [--digits-separator {,|_| }]
                [--verbose]
```

Loads benchmark results from the workspace, compares metrics across run
configs, and renders a Markdown or CSV report.

**Example:**
```bash
mlrun.py report --run-configs matmul-O0 matmul-O2 matmul-O3-simd \
                --target local-task --raw-data --out results/report.md
```

---

## Global Flags

These apply before the subcommand:

| Flag | Description |
|------|-------------|
| `--workspace DIR` | Override workspace root (default: `./workspace`) |
| `--project-config FILE` | Override project config path (default: auto-discover `mlrun.yaml`) |

---

## Workspace

Results are stored in a hierarchical directory:

```
workspace/
  run/
    <target>/                 e.g. local-task, vulkan, pixel9-pro
      <run_config>/           e.g. matmul-O3-simd
        <test_case>/          e.g. matmul-512x512
          run_meta.json       timestamp, exit code, stage timings
          logs/
            compile.log
            benchmark.log
          outputs/
            matmul-512x512.vmfb
            benchmark.json    Google Benchmark JSON output
```

The workspace location defaults to `./workspace` relative to the current directory.  Override with `--workspace` or set `workspace:` in `mlrun.yaml`.

---

## Configuration

### Build configs (`config/build/`)

| Config | Description |
|--------|-------------|
| `iree-cpu` | IREE for CPU (llvm-cpu backend, local-task driver) |
| `iree-gpu-vulkan` | IREE with Vulkan GPU support |
| `iree-prebuilt` | Use pre-installed binaries (no build required) |

### Run configs (`config/run/`)

| Config | Description |
|--------|-------------|
| `default` | matmul + conv2d on LLVM CPU |
| `matmul-llvmcpu` | Matmul at 64/128/512 sizes on CPU |
| `matmul-vulkan` | Matmul on Vulkan GPU |
| `conv2d-llvmcpu` | Conv2d variants on CPU |
| `matmul-O0` | Matmul, no optimizations (comparison baseline) |
| `matmul-O2` | Matmul, standard optimizations |
| `matmul-O3-simd` | Matmul, aggressive optimizations + SIMD |

### Report configs (`config/report/`)

| Config | Description |
|--------|-------------|
| `default` | Markdown table with wall time and CPU time |
| `performance` | Detailed comparison with improvement percentages |

---

## Project Config (`mlrun.yaml`)

Put rarely-changing settings here so you don't need to repeat CLI flags.
Place `mlrun.yaml` in your project directory; it is auto-discovered by
walking up from the current working directory.

```yaml
version: 1

sources:
  iree:
    url: https://github.com/iree-org/iree.git
    branch: main
    recurse_submodules: true
  iree-fork:
    url: https://github.com/myorg/iree.git
    branch: my-feature

workspace: ./workspace

build:
  config: iree-cpu
  jobs: 16

run:
  config: default
  target: local-task

tools:
  compile: workspace/build/iree-cpu/tools/iree-compile
  benchmark: workspace/build/iree-cpu/tools/iree-benchmark-module
```

Build configs reference a source by name:
```yaml
# config/build/iree-cpu.yaml
steps:
  - name: clone-iree
    type: git_clone
    source_name: iree       # resolves URL/branch from mlrun.yaml
    dest: src/iree
```

Priority: **CLI flags > `mlrun.yaml` > config file defaults**.

---

## IREE Pipeline Example

Each test case in a run config declares a pipeline of stages:

```yaml
test_cases:
  - name: matmul-128x128
    source: examples/iree/matmul.mlir
    function: matmul_128
    pipeline:
      - stage: compile
        tool: "{compile}"
        args:
          - "{source}"
          - --iree-hal-target-backends={backend}
          - -o
          - "{outputs_dir}/{name}.vmfb"
      - stage: benchmark
        tool: "{benchmark}"
        args:
          - --module={outputs_dir}/{name}.vmfb
          - --function={function}
          - --device={device}
          - --benchmark_format=json
        capture_output: true
        output_file: benchmark.json
```

**Template variables:**

| Variable | Value |
|----------|-------|
| `{source}` | Source MLIR file path |
| `{name}` | Test case name |
| `{outputs_dir}` | Path to `workspace/.../outputs/` |
| `{function}` | Function name to benchmark |
| `{device}` | Target device (e.g. `local-task`) |
| `{backend}` | Compiler backend (e.g. `llvm-cpu`) |
| `{compile}` | Path to `iree-compile` (from `tools:`) |
| `{benchmark}` | Path to `iree-benchmark-module` (from `tools:`) |

---

## Shell Completion

```bash
bash setup.sh   # one-time setup: creates .venv and registers completion
```

After that, press `Tab` to complete subcommands, config names, and flags:

```
$ ./mlrun.py build --build-config <Tab>
iree-cpu  iree-gpu-vulkan  iree-prebuilt

$ ./mlrun.py run --target <Tab>
local-task  local-sync  vulkan  cuda  metal
```

Alternatively, copy `completions/_mlrun` to a directory on your `$fpath`
for zsh completion without `argcomplete`.

---

## Testing

```bash
source .venv/bin/activate
pytest tests/ -v
```

All shell commands are mocked — tests run without IREE installed.

---

## Project Structure

```
mlrun.py                    Entry point
mlrun.yaml                  Project config (sources, workspace, defaults)
mlrun/
  cli.py                    Argument parsing + subcommand dispatch
  config/
    loader.py               YAML config loading
    project.py              mlrun.yaml loader
  build/builder.py          git_clone / cmake / script steps
  run/runner.py             Pipeline execution + workspace capture
  analyze/analyzer.py       Benchmark JSON parsing, comparison, reports
  workspace/workspace.py    Hierarchical result storage
  utils/shell.py            Subprocess wrapper
config/
  build/  *.yaml            Build configurations
  run/    *.yaml            Run configurations
  report/ *.yaml            Report configurations
examples/iree/              Sample MLIR inputs (matmul, conv2d, simple_add)
completions/_mlrun          Standalone zsh completion script
tests/                      pytest unit tests (106 tests)
```
