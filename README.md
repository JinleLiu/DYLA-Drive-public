# DYLA-Drive

DYLA-Drive grounds an English instruction in one of two observed route segments and uses measured vehicle state to control passage through it. Ordinary driving uses the Route-Commit-Recovery (R33) numerical planner. In instructed driving, the selected language adapter identifies the segment. Arrival updates a longitudinal reference on the native path, observes the rear bumper crossing the downstream boundary, and hands planning back to the native policy.

## Run the public CPU example

Use Python 3.10 or newer. The example supplies invented road geometry and requires no driving logs.

```bash
python -m pip install .
dyla-drive prompt examples/two_strips.json
dyla-drive speed-example
python -B scripts/check.py
```

The first command after installation prints the actual two-message model prompt and physical candidate ordering. The speed example emits time, distance, speed and acceleration in SI units. These are reference samples for testing the interface. Actual driving results below were computed in closed loop.

## Research implementation

| Component | Entry |
|---|---|
| R33 native route choice, priority and real submission | [RouteCommit](research_source/r33/code/route_commit33.py) and [risk arbitration](research_source/r33/code/risk_policy33.py) |
| English target comparison | [Language interface](src/dyla_drive/grounding.py) |
| Arrival tracking, protection, measured release and recovery | [Continuous.apply](research_source/r37/code/continuous37_arrival.py) |
| Portable reference integrator | [plan_speed](src/dyla_drive/arrival.py) and [registered overrides](config/arrival.json) |
| Native integrations, assumptions and third-party assets | [Integration guide](docs/integration.md) |
| Original source fingerprints | [Source manifest](docs/source_identity.json) |

## Closed-loop evidence

R38 evaluated 20 held-out project recordings under two traffic protocols, for 40 paired units and 200 episodes. Both opposed instructions were fulfilled for 11/40 units using the language adapter and 8/40 using a same-input text parser with the same executor. The recording-level paired difference was +7.5 percentage points (95% interval −10 to +27.5). The corresponding joint task-and-driving-quality counts were 7/40 and 5/40. An ordinary R33 run carried no instruction. The six ordinary-driving panel scores and coverage are in [results](docs/results.md).

These tests quantify the task and its costs. They do not establish a general language advantage in ordinary driving.

## Model inference

The optional binding command accepts an authorized local DeepSeek-R1-0528-Qwen3-8B checkout and a compatible ordinal-grounding PEFT adapter. It runs one BF16 CUDA forward pass, scores the first and second physical targets, and returns a finite contract. See [model identities](models/README.md).

```bash
python -m pip install '.[grounding]'
dyla-drive bind examples/two_strips.json --base /path/to/base --adapter /path/to/adapter
```

## Citation and terms

See [citation](CITATION.md) and [third-party notices](THIRD_PARTY_NOTICES.md).
