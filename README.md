# Federated Learning with gRPC

A minimal federated learning platform, using Flower as a conceptual reference, built in two phases:
a monolithic prototype (Phase 1), then a distributed version where independent
processes communicate only through gRPC (Phase 2).

| Phase | Content | Status |
|---|---|---|
| Phase 1 | Monolithic design and implementation (Python, single process) | Done |
| Phase 2 | Distributed version: Python Coordinator and CLI, Node.js Participants, gRPC and Protocol Buffers | Done |

## What it does

Several participants each hold private local data. A coordinator sends them the
current global model, each participant trains locally and returns only its updated
parameters, and the coordinator averages them into a new global model. This repeats
for a configurable number of rounds. The data never leaves the participant.

Example from the project statement: participants A, B and C produce local
results 10, 20 and 30, so the global model is (10 + 20 + 30) / 3 = 20.

## Project structure

    .
    |-- README.md
    |-- docs/
    |   |-- phase1_architecture.png        Phase 1 architecture diagram
    |   |-- phase1_class_diagram.png       Phase 1 class diagram
    |   |-- phase2_architecture.png        Phase 2 architecture diagram
    |   |-- phase2_sequence.png            Phase 2 sequence diagram (one training round)
    |   |-- class_protobuf_mapping.md      Phase 1 classes -> .proto messages
    |   `-- prompts/prompts.md             AI prompt documentation
    |-- phase1_monolith/
    |   `-- monolith.py                    the whole monolithic application
    |-- proto/
    |   |-- federated.proto                the gRPC contract shared by every Phase 2 process
    |   `-- generate.sh                    regenerates the Python stubs below
    |-- phase2_distributed/
    |   |-- python/
    |   |   |-- coordinator/               the gRPC server (only one process runs this)
    |   |   |   |-- coordinator.py             CoordinatorServicer + serve()
    |   |   |   `-- experiment_manager.py      experiments, rounds, validation, FedAvg (no gRPC)
    |   |   |-- cli/                       the management client
    |   |   |   `-- cli.py                     register / create / start / status / watch
    |   |   `-- generated/                 shared stubs, gitignored - see proto/generate.sh
    |   `-- node/
    |       `-- participant.js             one independent process per participant
    |-- scripts/
    |   `-- demo.sh                        runs coordinator + 2 participants + cli end to end
    `-- tests/
        |-- test_monolith.py               Phase 1: behavior, validation, failures, console
        |-- test_requirements.py           Phase 1: one test per requirement of the statement
        `-- test_phase2.py                 Phase 2: integration tests with real processes

# Phase 1: Monolithic implementation

All components run in one Python process and communicate through method calls.

## Requirements

- Python 3.9 or newer, no external packages

## Quick start

Run every command from the folder that contains this README.

Run the example scenario (A=10, B=20, C=30, result 20):

    python3 phase1_monolith/monolith.py

Run the tests (32 tests):

    python3 -m unittest discover -s tests -v

Start the interactive console:

    python3 phase1_monolith/monolith.py --cli

### Console commands

| Command | Description |
|---|---|
| `register <node_id> <v1,v2,...> [address]` | Add a participant holding this local data |
| `nodes` | List registered participants |
| `create [rounds=N] [lr=X]` | Create an experiment (defaults: rounds=1, lr=1.0) |
| `start <exp_id>` | Run the experiment |
| `status <exp_id>` | Show status, global model, history and per-round updates |
| `list` | List experiments |
| `help`, `quit` | Help and exit |

Example session (the final global model is 24.375):

    fl> register A 10
    fl> register B 40,40,40
    fl> create rounds=2 lr=0.5
    fl> start exp-1
    fl> status exp-1

## Architecture

Diagrams: `docs/phase1_architecture.png` and `docs/phase1_class_diagram.png`.

| Component | Responsibility |
|---|---|
| `AdminConsole` | User entry point: registers participants, creates and starts experiments, shows status |
| `FLServer` | Coordinator facade; its methods become the Coordinator RPCs in Phase 2 |
| `NodeRegistry` | Keeps track of registered participants |
| `ExperimentManager` | Experiment lifecycle and the round loop: distribute, train, validate, aggregate |
| `FedAvgStrategy` | Federated averaging, weighted by number of samples |
| `WorkerNode` | Participant: private data and local training |

Flow of one experiment:

1. `register` adds participants to the registry.
2. `create` and `start` create the experiment and begin the rounds.
3. For each round, a `RoundConfig` with the current global model is sent to every participant.
4. Each participant trains locally and returns a `ModelUpdate`.
5. The manager validates each update, then FedAvg aggregates them into the new global model.
6. After the last round the experiment is `COMPLETED`; `status` shows the result.

## Data structures

| Structure | Fields |
|---|---|
| `ExperimentStatus` | `CREATED`, `RUNNING`, `COMPLETED`, `FAILED` |
| `RoundConfig` (immutable) | `exp_id`, `round_num`, `learning_rate`, `global_weights` |
| `ModelUpdate` (immutable) | `exp_id`, `node_id`, `round_num`, `weights`, `num_samples` |
| `Experiment` | `exp_id`, `total_rounds`, `learning_rate`, `status`, `current_round`, `global_weights`, `node_ids`, `history`, `updates`, `error` |
| `WorkerNode` | `node_id`, `address`, private data |

## Design decisions

- **Simulated training.** `local = global + lr * (mean(data) - global)`. With `lr = 1` the result is
  the mean of the local data; with `lr < 1` and several rounds the global model converges gradually.
- **Weighted FedAvg.** Local models are averaged weighted by `num_samples`. With equal sample
  counts this is the plain mean.
- **Validation.** Experiment parameters (`rounds` >= 1, `lr` in (0, 1]), participant data (not empty,
  finite) and every returned update (right node, experiment, round, number of weights, samples > 0,
  finite values).
- **Failure handling.** A failing participant or an invalid update marks the experiment `FAILED` and
  stores the error. Earlier rounds are kept.
- **Snapshots.** Status queries return copies, never live state, like an RPC response.
- **Thread safety.** Training runs outside the lock, so `get_status` works while an experiment is
  `RUNNING`, as needed later in the distributed version.

## Testing

`tests/test_requirements.py` maps each requirement of the statement to a test:

| Requirement | Test |
|---|---|
| Register different participants | `test_R1_register_different_participants` |
| Start a federated learning job | `test_R2_start_a_federated_learning_job` |
| Distribute a training configuration | `test_R3_distribute_training_configuration_to_all_participants` |
| Execute local training on each participant | `test_R4_local_training_runs_on_each_participant_with_its_own_data` |
| Receive the local results | `test_R5_receive_local_training_results` |
| Aggregate into a global model | `test_R6_aggregate_results_into_a_global_model` |
| Query status and result | `test_R7_query_status_and_result` |
| Example scenario 10, 20, 30 gives 20 | `test_example_scenario_through_the_console` |

`tests/test_monolith.py` also covers weighted averaging, multi-round convergence,
invalid input, crashing participants, tampered updates, snapshots, reading status while
an experiment runs, and the console commands.

## Limitations (Phase 1)

- Training is simulated and the model is a plain list of numbers, as allowed by the statement.
- No persistence: everything lives in memory.
- A failing participant fails the whole experiment (no dropout tolerance).

# Phase 2: Distributed implementation

The same system as Phase 1, split into independent processes that only talk to each
other through gRPC, using the contract in `proto/federated.proto`. The **Coordinator**
is the only gRPC server; the **Management Client** (CLI) and every **Participant** are
its clients — nothing is ever pushed to a participant, they pull their own work.

Diagrams: `docs/phase2_architecture.png` (who talks to whom) and
`docs/phase2_sequence.png` (one full training round, message by message).
Development workflow (7 stages, AI-assisted steps): `docs/workflow.md`.
AI prompt log: `docs/prompts/prompts.md`.

## Requirements

- Python 3.9+ with `grpcio` (and `grpcio-tools` only if you need to regenerate the stubs)
- Node.js 18+ for the participant

## Quick start

Run every command from the folder that contains this README.

```bash
pip install grpcio grpcio-tools
bash proto/generate.sh                         # generates the stubs both services need
(cd phase2_distributed/node && npm install)
```

Then, in four terminals:

```bash
# 1) coordinator
cd phase2_distributed/python/coordinator && python3 coordinator.py

# 2, 3) participants - each with its own private data
node phase2_distributed/node/participant.js --id A --data 10,10,10
node phase2_distributed/node/participant.js --id B --data 30,30,30

# 4) management client
cd phase2_distributed/python/cli && python3 cli.py
fl-grpc> register A
fl-grpc> register B
fl-grpc> create 1 1.0
[OK] Created experiment: exp-3e3ce9      # use the id printed here, it's random
fl-grpc> start exp-3e3ce9
fl-grpc> watch exp-3e3ce9
```

Or run the whole thing automatically:

```bash
bash scripts/demo.sh
```

### CLI commands

| Command | Description |
|---|---|
| `register <node_id>` | register a participant (start it first with the same `--id`) |
| `list` | list registered participants |
| `create <rounds> <lr>` | create an experiment, e.g. `create 2 0.5` |
| `start <exp_id>` | start training (returns immediately) |
| `status <exp_id>` | show status and results |
| `watch <exp_id>` | poll the status until `COMPLETED` or `FAILED` |
| `help`, `exit` | help and exit |

## Architecture

| Component | File | Responsibility |
|---|---|---|
| `CoordinatorServicer` | `coordinator/coordinator.py` | the gRPC server: participant registry + all 7 RPCs |
| `ExperimentManager` | `coordinator/experiment_manager.py` | experiments, rounds, validation, FedAvg (pure logic, no gRPC) |
| CLI | `cli/cli.py` | gRPC client: register, create/start an experiment, check status |
| Participant | `node/participant.js` | gRPC client: polls for a task, trains locally, submits its result |
| generated stubs | `generated/federated_pb2*.py` | one shared copy both `coordinator/` and `cli/` import (they add it to `sys.path` at startup) |

How a round works:

1. `StartTraining` assigns every registered participant to the experiment and opens round 1.
2. Each participant calls `GetTrainingTask` every second; it gets the task once there is one.
3. The participant trains on its private data and calls `SubmitTrainingResult`.
4. Once every assigned participant has submitted, the Coordinator aggregates with FedAvg and
   opens the next round, or marks the experiment `COMPLETED`.

## Design decisions

- **Pull model.** Participants are gRPC clients using `GetTrainingTask`/`SubmitTrainingResult`;
  the Coordinator never calls out to a participant.
- **Polling instead of streaming**, for simplicity (every ~1s).
- **`CreateExperiment` is separate from `StartTraining`**, so the CLI can create, then start.
- **Registration by id.** A participant is started with `--id A`, then registered from the CLI
  with the same id; until then its requests get `NOT_FOUND`.
- **Participants stay running** between experiments.
- **Each result is checked** before it's accepted (unknown experiment, wrong state, wrong
  participant, wrong round, duplicate, malformed data), each with its own gRPC status code.
- **Round timeout (30s default).** A participant that never submits fails the experiment.
- **Data stays local**: only weights and a sample count ever cross the wire.

## Testing

`tests/test_phase2.py` starts a real Coordinator and real Node.js participant processes and
drives them exactly like the CLI would, covering registration, the full round loop, validation
errors, timeouts, and the spec example (A=10, B=20, C=30 → global model 20.0).

```bash
python3 -m unittest tests.test_phase2 -v
```

## Limitations (Phase 2)

- Polling (≈1s) rather than a streaming RPC, so there's a small delay before a participant
  picks up a new round.
- One Coordinator process; no persistence or restart recovery if it crashes mid-experiment.
- No TLS/auth on the gRPC channel (plaintext, localhost-oriented demo).
