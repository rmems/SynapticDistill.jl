# SynapticDistill.jl

[![CI](https://github.com/rmems/SynapticDistill.jl/actions/workflows/ci.yml/badge.svg)](https://github.com/rmems/SynapticDistill.jl/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE-APACHE)

**Repository:** [`rmems/SynapticDistill.jl`](https://github.com/rmems/SynapticDistill.jl)

**Modular online training for spiking neural networks in Julia — E-prop, OTTT, and more. Works with pure SNNs or hybrid teacher-student systems.**

`SynapticDistill.jl` is a flexible and performant library for training spiking neural networks (SNNs) using online (event-based) learning rules. It is designed to be framework-agnostic, allowing researchers to bring their own models, model-step callbacks, loss functions, and data sources. Canonical home is [`rmems/SynapticDistill.jl`](https://github.com/rmems/SynapticDistill.jl) after the Limen-Neural → rmems transfer (`Limen-Neural/SynapticDistill.jl` redirects here).

```julia
using Pkg
Pkg.add(url="https://github.com/rmems/SynapticDistill.jl")
```

## Core Philosophy

- **Bring any model step**: The package does not own a global `forward` implementation. Callers inject a pure function or callable object that maps `(model, spikes::SpikeBatch)` to the model output used by the loss.
- **Bring any loss**: The training process is driven by a user-provided loss function. This can be a standard metric like mean squared error for pure SNN tasks, or it can be a distillation loss derived from a frozen teacher model in a hybrid setup.
- **Apply any rule**: The library provides a modular system for learning rules, starting with e-prop and OTTT. Researchers can easily add their own rules.
- **Update only the SNN**: In hybrid systems, the library is designed to update only the SNN parameters, leaving any external teacher model frozen.

## Scope and ownership boundaries

`SynapticDistill.jl` provides modular online training for spiking neural networks in Julia. It is intentionally framework-agnostic.

### Owns

- Differentiable/online distillation and teacher-student knowledge transfer
- E-prop, OTTT, and surrogate-gradient training rules
- Gradient computation for spiking neurons
- Training-loop utilities and callbacks

### Does not own

- Reward-modulated STDP or Hebbian learning
- IPC wire protocol types
- Domain-specific model architectures
- Hardware-specific optimizations (unless generic)

### Boundary with plasticity-lab (Linear LIM-25)

This package lives under **rmems**. The STDP / Hebbian peer has **not** transferred (`rmems/plasticity-lab` does not exist). Keep linking the still-live external peer; do not invent an rmems plasticity-lab URL.

- `SynapticDistill.jl` (Julia, [`rmems/SynapticDistill.jl`](https://github.com/rmems/SynapticDistill.jl)): differentiable or online distillation and teacher-student knowledge transfer.
- [`plasticity-lab`](https://github.com/Limen-Neural/plasticity-lab) (Rust; still `Limen-Neural/plasticity-lab`): reward-modulated STDP / Hebbian plasticity rules and online low-level weight delta computation.
- `SynapticDistill.jl` must not become the home for STDP logic; `plasticity-lab` must not absorb distillation logic.

See the matching boundary note in the [`plasticity-lab` README](https://github.com/Limen-Neural/plasticity-lab#scope-and-ownership-boundaries) (intentional external-peer link) and the Linear issue [LIM-25](https://linear.app/rpd-34/issue/LIM-25/plasticity-lab-clarify-ownership-boundary-with-synapticdistilljl).

## Quick Start (Pure SNN Training)

Here's a simple example of how to train an SNN using an injected model step and a standard loss function.

```julia
using SynapticDistill
using Statistics

# 1. Define your SNN model
mutable struct MySNN
    weights::Matrix{Float32}
end

model = MySNN(rand(Float32, 10, 10))

# 2. Create a batch of spike data
spike_data = Float32.(rand(0:1, 10, 100))
spike_batch = SpikeBatch(spike_data, nothing, nothing)

# 3. Inject a model step. It can be any callable with this signature:
#    (model, spikes::SpikeBatch) -> output
function model_step(model, spikes::SpikeBatch)
    rates = vec(mean(spikes.spikes; dims=2))
    return (logits = model.weights * rates,)
end

# 4. Define a loss function over the model-step output
mse_loss(output) = sum(output.logits .^ 2)

# 5. Run a training step
model, state = train_step!(model, spike_batch, mse_loss; forward_fn=model_step, rule=:eprop)

println("Loss: ", state.loss)
```

For a complete, runnable example, see [`examples/pure_snn_training.jl`](examples/pure_snn_training.jl).

## Hybrid Usage (Teacher-Student Distillation)

`SynapticDistill.jl` can be used in hybrid systems where an SNN is trained to distill knowledge from a larger teacher model. Keep teacher-specific integration outside this package: capture the teacher targets in your loss function, and inject only the SNN's model step.

```julia
# Assume `teacher_targets` came from your application-specific teacher pipeline.
teacher_targets = get_teacher_targets(batch_id)

function model_step(model, spikes::SpikeBatch)
    return (logits = run_snn(model, spikes.spikes),)
end

loss_fn = output -> cross_entropy(output.logits, teacher_targets)

model, state = train_step!(model, spike_batch, loss_fn; forward_fn=model_step, rule=:eprop)
```

For a complete, runnable example, see [`examples/hybrid_moe_training.jl`](examples/hybrid_moe_training.jl).

## Available Rules

Implemented in [`src/rules/eprop.jl`](src/rules/eprop.jl) and [`src/rules/ottt.jl`](src/rules/ottt.jl). `train_step!` applies the chosen rule to `model.weights` in place (default SGD, learning rate `0.001`). A custom `optimizer(W, G)` must mutate `W` (`model.weights`) in place. `train_step!` ignores its return value, so a function that returns new parameters is not applied. Carry `state.traces` into the next call as `traces`. `trace_lambda` defaults to `0.95` and must be finite and in `[0, 1)`. `state.gradients` is the rule-specific gradient, not the weight delta and not the object passed to `optimizer`: an `n_out × n_pre` matrix for `:eprop` and `:ottt`, or a Zygote `NamedTuple` for `:surrogate`. The optimizer receives the extracted weight gradient: that matrix, or the `NamedTuple`'s `weights` field, converted to `Float32` and reshaped to `size(model.weights)`.

- `:eprop`: Eligibility propagation for a linear readout. The presynaptic trace is `y[t] = λ y[t-1] + pre[t]`. The weight gradient is `∂L/∂logits` outer-producted with the time-averaged trace, scaled by `(1-λ)`. This is not a full recurrent eligibility vector: there is no per-synapse trace and no surrogate factor inside the rule.
- `:ottt`: Online Spatio-Temporal Trace Training on the same presynaptic trace. When `output.logits` is an `n_out × T` matrix, each timestep’s `∂L/∂logits` is paired with that timestep’s trace. A vector `logits` has no per-timestep signal, so the update matches `:eprop` and `state.traces` records `time_resolved = false`.
- `:surrogate`: Zygote gradient through the injected model step. `state.gradients` is that Zygote gradient (a `NamedTuple` with `weights` for a struct model), not the `n_out × n_pre` matrix returned by `:eprop` and `:ottt`.

`update_eprop!` and `update_ottt!` are exported. They return `(gradients, traces)` and do not run the optimizer. `train_step!` is what writes `model.weights`.

## FPGA export (Q8.8 `.mem`)

`export_q88_mem` writes distilled parameters as Q8.8 `.mem` files that
[`rmems/silicon-bridge`](https://github.com/rmems/silicon-bridge) loads byte-for-byte:

```julia
using SynapticDistill
export_q88_mem("out/"; thresholds = th, weights = W, decay = dec)  # W is N × n_inputs
```

Files: `parameters.mem` (thresholds), `parameters_weights.mem` (row-major
`neuron × input`), `parameters_decay.mem`, and optionally
`parameters_output_weights.mem` (pass `output_weights = R`, `N × K`; written class-major `K × N`, `addr = class * N + neuron`; a stale file is removed when omitted).

Format (matches silicon-bridge `encode_q88_signed_full` / `write_mem_file`): 16-bit
signed two's-complement word = `Float32(value) × 256`, **truncated toward zero**, saturating at
`8000`/`7FFF` (`-128.0` … `127.99609375`), `NaN` → `0000`; one uppercase 4-digit hex
word per line (`FF00` = -1.0). `to_q88`, `q88_hex`, `q88_to_float`, and `read_q88_mem`
expose the codec. Parity is tested against a real silicon-bridge output in
`test/fixtures/silicon_bridge_4x6/`. `parameters.json` metadata is not written.

## Custom Model Steps and Loss Functions

A `ModelStep` is any callable object with signature `(model, spikes::SpikeBatch) -> output`. The output can be any Julia value accepted by your loss function, such as a named tuple containing logits, spike counts, membrane potentials, or task-specific metrics.

Any function that takes that output and returns a scalar loss is a valid loss function.

## Spikenaut sidecar (`scripts/spikenaut_train.jl`)

Standalone trainer (JSON3 + stdlib only — it does **not** `using SynapticDistill`). When pointed at legal v3 `state_telemetry` JSONL, this script **can** train and export signed two's-complement Q8.8, outgoing Dale 12:4 (75:25; 4 I — informal “80:20” was Dale shorthand for the I count, not the ratio), and K-WTA. That is a **capability** of the sidecar, not a claim that `rmems/Spikenaut-SNN` `dataset/merged_v2/` has already been replaced, that Hamming / Spikenaut-SNN#4 is cleared, that Spikenaut-SNN#13 is closed, that Hugging Face was published, or that silicon weight-load is ready.

A run writes a **local** 16×16 LIF `snn_model.json` and signed Q8.8 `.mem` files into the `out_dir` you pass. Outgoing Dale (readout only) and K-WTA stay on during training; incoming `W` is **signed-capable** (`W_MIN < 0`) and has no Dale sign lock — "unsigned" would mean the old smoking-gun Q8.8 clamp, which this script does not use. Health evaluation is `k=none` on **test** `gpu-000170..198` (mean pairwise cofire, all-16, I spikes) and does not mutate the bank that `export_artifacts` serializes. CLI split must be **train** (default); `val` / `test` error instead of `tick!(learn=true)` on the holdout. A JSONL with no test episodes errors instead of silently evaluating train. JSON `null` on a live key still counts; the value encodes as 0 (T=0 stays 0).

**Anti-clone knobs** (Scientist exp-023 measured these on a 5-ep local run, seed 123: cofire 0.733, I live, 10/12 unique active Q8.8). The knobs are in this script: live-row cosine repulsion (`DIV_LR=0.00035`, `DIV_COS_MIN=0.55`), I-drive (`I_DRIVE=0.05`, `I_THRESH=0.90`), train K-WTA quota (`I_WTA_MAX=2`, `E_WTA_MIN=2`), milder LTD (`STDP_LTD=0.0008`), homeostatic thresh (`RATE_TARGET=0.12`). Optional CLI seed (default 123). Encoder / holdout / health_eval contract unchanged. That measurement is **not** a promoted `merged_v2` health-PASS.

It trains on the **legal v3 `state_telemetry` encoder**, not `qubic_ticks_snn` `*_derived` columns (those are a closed form of `tick_rate`; Spikenaut Scientist exp-008, 0 mismatches / 27430). Pointing the sidecar at derived-only JSONL errors instead of silently training on forbidden sensors.

**Live columns** (axons 0..4; survive train AND val AND test; exp-008):

`mem_util_pct`, `power_w`, `gpu_temp_c`, `sm_clock_mhz`, `mem_clock_mhz`

Axons 5..15 are unused width, held at 0 — not fake channels and not first-differences. Do not use `fan_speed_pct` or `vddcr_gfx_v` (constant on val), `vram_temp_c` (`gpu_temp+8` except idle 0), or `step_idx`. Reward and readout targets use live `power_w` and `gpu_temp_c`.

**Frozen minmax** (v3 `state_telemetry` train split, sha lineage `74acdd0f`). Clamp to `[0, 1]` after scale. Do not refit on val/test:

| column | min | max |
| --- | --- | --- |
| `mem_util_pct` | 0 | 75 |
| `power_w` | 8.527000427246094 | 302.8450012207031 |
| `gpu_temp_c` | 0 | 69 |
| `sm_clock_mhz` | 180 | 2910 |
| `mem_clock_mhz` | 405 | 14801 |

**Episode holdout** (`episode_id`; never shuffle rows across episodes; `ts_utc` is not invented):

- train `gpu-000000..138`
- embargo 139
- val `gpu-000140..168`
- embargo 169
- test `gpu-000170..198`

Ingest is JSONL. Published v3 shards are parquet; this sidecar does not convert them or fabricate timestamps. Pass JSONL records that already carry the five live fields plus a six-digit `episode_id` (`gpu-######`). A missing or malformed v3 `episode_id` errors instead of silently dropping the row.

The sidecar has its own environment (`scripts/Project.toml`) because JSON3 is
not a dependency of the package itself — run it with `--project=scripts`, not
`--project=.`:

```bash
julia --project=scripts -e 'using Pkg; Pkg.instantiate()'   # once

julia --project=scripts scripts/spikenaut_train.jl \
  /path/to/state_telemetry.jsonl \
  5 /tmp/spikenaut-out train 123
```

The library rules (`update_eprop!` / `update_ottt!`) in `src/rules/` are not used by this sidecar script; do not add this package to the Rust `Cargo.toml`.

**`merged_v2` replacement source (capability, not done).** This script can write the five-file FPGA layout below to a local `out_dir`. A later health-PASS retrain *could* replace `rmems/Spikenaut-SNN` `dataset/merged_v2/` from those files. **None of that has happened from this path:** the sidecar does not write the Spikenaut-SNN tree, does not publish Hugging Face, does not load silicon, and does not overwrite `merged_v2`. Spikenaut-SNN#13 stays open. Promotion would be a separate Spikenaut-SNN PR after k=none test bars (exp-009 / exp-023). Do not treat the published ramp as this script's output.

| file | count / role |
| --- | --- |
| `snn_model.json` | 16 neurons + encoder / Dale / signed-Q8.8 metadata |
| `parameters.mem` | 16 thresholds |
| `parameters_weights.mem` | 256 signed Q8.8 hidden (neuron-major) |
| `parameters_decay.mem` | 16 keep factors (`0.85`) |
| `parameters_output_weights.mem` | 48 signed Q8.8 readout (neuron-major, Dale 12:4) |

Cite: **Spikenaut Scientist** · exp-008..023.

## Integration

`SynapticDistill.jl` is intentionally framework-agnostic. Application-specific IPC, teacher-model execution, hardware interfaces, and domain-specific model architectures should live in caller code and connect through injected model-step and loss callbacks.

## Wiki

The GitHub wiki is **enabled under rmems** (`has_wiki: true`). Browse [`rmems/SynapticDistill.jl/wiki`](https://github.com/rmems/SynapticDistill.jl/wiki) (HTTP 200). Wiki remote: `https://github.com/rmems/SynapticDistill.jl.wiki.git`. Pages already exist (Home, Overview, Getting Started, and the rest of the transferred map). Live install / blob links on those pages should use `rmems/SynapticDistill.jl`. Generated Devin DeepWiki footers that still cite a pre-transfer `Limen-Neural/SynapticDistill.jl` snapshot are historical provenance only.

### Offline replay of a published merged_v2 bank

The separate [replay example](scripts/spikenaut_replay.jl) loads the published
16×16 hidden bank from signed Q8.8 memory files. It reads the threshold and decay
keep factor for each neuron and decodes the hidden matrix in neuron-major order.
The injected model step computes `voltage = keep .* membrane + weights * stimulus`.
Its logits are the pre-reset voltage minus the threshold. The loss fits the
observed spike bits with binary logistic loss, and `train_step!` updates only the
in-memory hidden weights. Each threshold crossing resets that neuron's voltage
to zero. Each episode resets membrane and learning traces.

Prepare two JSONL files from session captures. Match the stimulus and observed
hidden spike bits by hardware tick, using the bank's channel and neuron order.
Each line has the following shape:

```json
{"episode_id":"session-a","step_idx":0,"stimulus":[1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"observed_spikes":[0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0]}
```

`stimulus` contains 16 pre-encoded inputs in [0, 1] and `observed_spikes`
contains 16 binary values. Start each episode on the first tick after a
verified zero-membrane reset and stage that tick as `step_idx: 0`. Keep all
subsequent ticks consecutive. For one-based logs, convert the original reset
tick to zero. An excerpt that starts mid-episode needs the preceding frames
back to the reset boundary, since renumbering the excerpt loses the prior
membrane state. Use distinct session IDs in train and test, and keep held-out
lineages separate upstream. The example accepts aligned frames. For raw v3
state telemetry, the sidecar above provides the existing encoder. For gameplay
captures, pin the source revision, feature ordering and tick alignment before
staging frames from the upstream replay log.

Stage per-neuron spike bits from a source with K-WTA and inhibitory drive
both disabled. This replay fires and resets every neuron that crosses its
threshold. The default upstream frozen replay applies K-WTA and inhibitory
drive, which change the scored spikes and the membrane carried into later
ticks. The JSONL rows carry no policy metadata, so verify the source settings
before staging frames. Aggregate FPGA spike counts cannot supply these bits.

From the repository root:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=scripts -e 'using Pkg; Pkg.instantiate()'
julia --project=. -e 'push!(LOAD_PATH, abspath("scripts")); include("scripts/spikenaut_replay.jl"); SpikenautReplay.main(ARGS)' -- /path/to/merged_v2 train.jsonl test.jsonl ottt
```

The report gives mismatched and total neuron-tick bits on the same held-out
frames before and after fitting. Divide mismatches by compared bits for the
normalized Hamming distance. Replay has no random sampling or shuffling. Record
the input and bank hashes, Julia version and rule for reproducibility. Both
`eprop` and `ottt` exercise the package callbacks. With a single timestep per
update, their gradient formulas coincide.

This is a Float32 reference initialized from Q8.8 words. Its comparison covers
hidden spikes. FPGA arithmetic, readout, STDP updates, and weight readback need
separate qualification. The checked-in tests exercise synthetic frames.

## License

This project is dual-licensed under either the [MIT License](LICENSE) or the [Apache License 2.0](LICENSE-APACHE), at your option.

## Contributing

Contributions are welcome! Please open an issue or pull request to discuss your ideas.
