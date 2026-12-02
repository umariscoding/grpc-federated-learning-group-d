# Phase 2: Distributed architecture (pull model)

Each box is an independent process. Components communicate only through gRPC,
using the contract in `proto/federated.proto`. The Coordinator is the only gRPC server:
the Management Client and the Participants are its clients, as proposed in the statement.

```mermaid
flowchart LR
    CLI["Management Client<br/>Python CLI<br/>cli.py"]
    subgraph COORD["Coordinator Service (Python, gRPC server :50050) - coordinator.py"]
        REG["Participant registry<br/>NodeInfo per participant"]
        MGR["Experiment manager<br/>current task per round,<br/>results received"]
        VAL["Result validation"]
        AGG["FedAvg aggregation<br/>weighted by num_samples"]
        TMO["Round timeout watcher"]
    end
    PA["Participant A<br/>Node.js gRPC client<br/>private local data"]
    PB["Participant B<br/>Node.js gRPC client<br/>private local data"]

    CLI -- "RegisterParticipant, ListParticipants,<br/>CreateExperiment, StartTraining, GetTrainingStatus" --> COORD
    PA -- "GetTrainingTask (polling)<br/>SubmitTrainingResult" --> COORD
    PB -- "GetTrainingTask (polling)<br/>SubmitTrainingResult" --> COORD
```

| Process | Language | gRPC role |
|---|---|---|
| Coordinator | Python | Server (the only one) |
| Management Client | Python | Client of the Coordinator |
| Participant | Node.js | Client of the Coordinator |

## How a round works

1. `StartTraining` assigns the registered participants to the experiment and opens round 1:
   the Coordinator stores one task (`RoundConfig` with the current global weights).
2. Each participant calls `GetTrainingTask` every second. While it has a task to do, it receives it;
   otherwise `has_task` is false and it asks again later.
3. The participant trains on its private data and calls `SubmitTrainingResult` with its `ModelUpdate`.
4. When every assigned participant has submitted, the Coordinator aggregates with FedAvg, stores a
   `RoundSummary`, and opens the next round, or marks the experiment `COMPLETED`.

## Design decisions

- **Pull model, as proposed by the statement.** Participants are gRPC clients and use the statement's
  operations `GetTrainingTask` and `SubmitTrainingResult`. Participants only need the Coordinator's
  address, as in Flower, where clients connect to the server.
- **Polling instead of streaming**, because it is simpler and enough for this prototype
  (a participant asks every second).
- **`CreateExperiment` added**, separate from `StartTraining`, because the demo creates and starts an
  experiment as two steps; results are retrieved with the experiment id.
- **`ListParticipants` added** for the CLI `list` command.
- **Registration by id.** A participant is started with `--id A`, then registered from the CLI with the
  same id. Until then, its requests get `NOT_FOUND` and it keeps waiting. The registry stores
  participant information only, never their data.
- **Participants stay running** between experiments, so several experiments can run without restarting them.
- **Each result is checked** before it is accepted:

  | Check | gRPC status code |
  |---|---|
  | Unknown experiment | `NOT_FOUND` |
  | Experiment not running | `FAILED_PRECONDITION` |
  | Participant not assigned to the experiment | `PERMISSION_DENIED` |
  | Result for another round than the current one | `FAILED_PRECONDITION` |
  | Second result from the same participant for the same round | `ALREADY_EXISTS` |
  | Wrong number of weights, samples <= 0, non-finite values | `INVALID_ARGUMENT` |

- **Round timeout (30 s by default).** If a participant never submits (crashed or never started), the
  experiment is marked `FAILED` with the list of missing participants.
- **`GetTrainingStatus` shows progress**: current round and number of results received.
- **Data stays local**: participants send only weights and a sample count, never their data.
