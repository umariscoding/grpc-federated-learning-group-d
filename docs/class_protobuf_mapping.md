# Data structures and their Protocol Buffers messages

## Protobuf messages (`proto/federated.proto`)

```mermaid
classDiagram
    direction LR
    class NodeInfo {
        string node_id
        string address
    }
    class ModelParameters {
        repeated double values
    }
    class RoundConfig {
        string exp_id
        int32 round_num
        double learning_rate
        ModelParameters global_weights
    }
    class ModelUpdate {
        string exp_id
        string node_id
        int32 round_num
        ModelParameters weights
        int32 num_samples
    }
    class RoundSummary {
        int32 round_num
        repeated ModelUpdate updates
        ModelParameters global_weights
    }
    class Experiment {
        string exp_id
        ExperimentStatus status
        int32 current_round
        int32 total_rounds
        double learning_rate
        ModelParameters global_weights
        repeated string node_ids
        repeated RoundSummary rounds
        string error
        int32 updates_received
    }
    class ExperimentStatus {
        <<enumeration>>
        EXPERIMENT_STATUS_UNSPECIFIED
        CREATED
        RUNNING
        COMPLETED
        FAILED
    }
    class GetTrainingTaskResponse {
        bool has_task
        RoundConfig task
    }
    RoundConfig --> ModelParameters
    ModelUpdate --> ModelParameters
    RoundSummary --> ModelUpdate
    Experiment --> RoundSummary
    Experiment --> ExperimentStatus
    Experiment --> ModelParameters
    GetTrainingTaskResponse --> RoundConfig
```

## Correspondence with the Phase 1 monolith (`phase1_monolith/monolith.py`)

| Phase 1 (Python class or field) | Phase 2 (Protobuf) |
|---|---|
| `ExperimentStatus` enum | `enum ExperimentStatus` (adds `UNSPECIFIED = 0`, required by proto3) |
| `Weights` (tuple of floats) | `message ModelParameters { repeated double values }` |
| `WorkerNode.node_id`, `WorkerNode.address` | `message NodeInfo` |
| `RoundConfig` | `message RoundConfig` (the training task) |
| `ModelUpdate` | `message ModelUpdate` (the training result) |
| `Experiment.updates` + `Experiment.history` | `repeated RoundSummary rounds` |
| `Experiment` | `message Experiment` (+ `updates_received` for progress) |
| `FLServer.register_node` | `rpc RegisterParticipant` |
| `FLServer.list_nodes` | `rpc ListParticipants` |
| `FLServer.create_experiment` | `rpc CreateExperiment` |
| `FLServer.start_experiment` | `rpc StartTraining` (returns at once) |
| `FLServer.get_status` | `rpc GetTrainingStatus` |
| Manager sends `RoundConfig` to `WorkerNode.train` | Participant calls `rpc GetTrainingTask` |
| `WorkerNode.train` returns `ModelUpdate` | Participant calls `rpc SubmitTrainingResult` |
| `ExperimentManager._validate` | Checks in `SubmitTrainingResult` (gRPC status codes) |

`double` is used instead of `float` because Python floats and JavaScript numbers are 64-bit:
a 32-bit `float` would round values in transit.

## Service

| Service | Hosted by | Called by | RPCs |
|---|---|---|---|
| `Coordinator` | Python, :50050 | CLI | RegisterParticipant, ListParticipants, CreateExperiment, StartTraining, GetTrainingStatus |
| `Coordinator` | Python, :50050 | Participants | GetTrainingTask, SubmitTrainingResult |
