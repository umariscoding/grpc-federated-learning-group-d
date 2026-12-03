# Phase 2: Sequence of the demo scenario (pull model)

```mermaid
sequenceDiagram
    participant CLI as Management Client (Python)
    participant C as Coordinator (Python, :50050)
    participant A as Participant A (Node.js)
    participant B as Participant B (Node.js)

    Note over A,B: started with --id A / --id B, poll the coordinator every second
    CLI->>C: RegisterParticipant(A)
    CLI->>C: RegisterParticipant(B)
    CLI->>C: CreateExperiment(total_rounds, learning_rate)
    C-->>CLI: exp_id
    CLI->>C: StartTraining(exp_id)
    C-->>CLI: status RUNNING
    loop each round r = 1..N
        A->>C: GetTrainingTask(A)
        C-->>A: RoundConfig(exp_id, r, lr, global_weights)
        Note over A: local training on private data
        A->>C: SubmitTrainingResult(ModelUpdate)
        B->>C: GetTrainingTask(B)
        C-->>B: RoundConfig(exp_id, r, lr, global_weights)
        Note over B: local training on private data
        B->>C: SubmitTrainingResult(ModelUpdate)
        Note over C: all results received: FedAvg, store RoundSummary, next round
    end
    CLI->>C: GetTrainingStatus(exp_id)
    C-->>CLI: Experiment(COMPLETED, global_weights = [20.0], rounds)
```
