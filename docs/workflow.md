# Development workflow

From the problem statement to the final prototype, in the 7 stages of the statement.
Purple steps are AI-assisted (see `docs/prompts/prompts.md`).

```mermaid
flowchart TD
    S1["1. Problem analysis<br/>Artifact: functionalities, actors, data"]
    S2["2. Monolithic design<br/>Artifacts: architecture diagram, class diagram"]
    S3["3. Monolithic implementation<br/>Artifacts: monolith.py, 32 unit tests"]
    S4["4. Distributed architecture<br/>Artifacts: phase2_architecture.png, phase2_sequence.png"]
    S5["5. Protocol design<br/>Artifact: proto/federated.proto (pull model)"]
    S6["6. Distributed implementation<br/>Artifacts: coordinator, experiment manager, CLI (Python), participant (Node.js)"]
    S7["7. Integration and testing<br/>Artifacts: test_phase2.py, scripts/demo.sh, result 20.0"]

    S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7
    S2 -. "components and data structures" .-> S4
    S3 -. "reference result 20.0, logic to port" .-> S6
    S5 -. "generated stubs (Python), loaded at runtime (Node.js)" .-> S6
    S7 -. "bugs found, fixes" .-> S6

    AI1["AI: review of the diagrams"]:::ai -.-> S2
    AI2["AI: code, tests and review"]:::ai -.-> S3
    AI3["AI (ChatGPT, Claude): gRPC explanation, proto design"]:::ai -.-> S5
    AI4["AI: end-to-end review and bug fixes"]:::ai -.-> S7
    classDef ai fill:#EEEDFE,stroke:#534AB7,color:#26215C
```

| Stage | Main artifacts | Used next for |
|---|---|---|
| 1. Problem analysis | Functionalities, actors, data | Monolithic design |
| 2. Monolithic design | Architecture and class diagrams | Implementation, then service boundaries |
| 3. Monolithic implementation | `monolith.py`, tests | Reference result and logic for Phase 2 |
| 4. Distributed architecture | Architecture and sequence diagrams | Defining the services |
| 5. Protocol design | `federated.proto` | Generated code for both languages |
| 6. Distributed implementation | Coordinator, experiment manager, CLI, participant | Integration |
| 7. Integration and testing | Integration tests, demo script | Final demo |

## How the team worked

1. Agreed on the `.proto` contract first; nobody changes it without telling the group.
2. One branch per part, merged into `main` through a reviewed pull request.
3. Merged in dependency order: contract, experiment manager, coordinator, participant, CLI, tests and demo.
