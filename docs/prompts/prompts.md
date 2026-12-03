# AI prompt log

Tools used:
- **Claude (Anthropic)**: explanations, code generation and review, debugging.
- **ChatGPT (OpenAI)**: theoretical understanding of federated learning and gRPC.

Only the prompts that influenced the design or the implementation are listed.

| # | Stage | Purpose | Prompt | Tool | Result and how it was used |
|---|---|---|---|---|---|
| 1 | 1. Problem analysis | Understand federated learning | "What is federated learning and how do Flower's server, clients and strategy work?" | ChatGPT | Understood the roles (coordinator, participants, aggregation) used in our design |
| 2 | 1. Problem analysis | Plan the project | "Help me understand this project statement and plan it phase by phase" | Claude | A step-by-step plan following the 7 stages of the statement |
| 3 | 2. Monolithic design | Check my architecture diagram | "Is my architecture diagram correct and complete for this phase?" | Claude | Added the registry link, a separate status arrow and the round-loop label |
| 4 | 2. Monolithic design | Check my class diagram | "Is my class diagram consistent with my architecture?" | Claude | Removed methods that contradicted the push design, added the participant address |
| 5 | 3. Monolithic implementation | Check and test the monolith Implementation | "Check if the Implementation is consistent with my diagram, add tests" | Claude | `monolith.py` and its tests, then reviewed and simplified |
| 6 | 3. Monolithic implementation | Fix technical issues | "Why does this command fail?", "How do I fix this git error?" | Claude | Fixed path, virtual environment and git problems |
| 7 | 4. Distributed architecture | Understand gRPC | "What is gRPC, what are stubs, channels and status codes?" | ChatGPT | Understood the client/server roles and call types |
| 8 | 4. Distributed architecture | Apply gRPC to our project | "Explain how gRPC will be used in this project and which process is client or server" | Claude | Explanation of client and server roles; we first chose a push model, then switched to pull (row 12) |
| 9 | 5. Protocol design | Define the contract | "Help me write the .proto with our monolith's data structures" | Claude | Claude drafted the .proto from our data structures; we checked it against the statement, kept CreateExperiment and ListParticipants, and compiled it in Python and Node.js |
| 10 | 6. Distributed implementation | Review the distributed code | "Is my Phase 2 correct and ready to push?" | Claude | Review found a CLI infinite loop and missing validation; we applied the proposed fixes and re-ran the demo (result 20.0) |
| 11 | 7. Integration and testing | Test and document | "Help me finish what is missing in the project" | Claude | Claude generated the integration tests, demo script and documentation drafts; we ran and checked them (51 tests, demo 20.0) and adapted them to the final folder layout |
| 12 | 5. Protocol design | Follow the statement's operations | "Switch to GetTrainingTask and SubmitTrainingResult, as asked in the project" | Claude | Team decision to follow the statement; Claude rewrote the participant and coordinator for the pull model and split the coordinator into server and experiment manager; we tested each part before pushing |

## Other tools (not AI)

| Tool | Use |
|---|---|
| Mermaid (mermaid.live) | Drawing and exporting all diagrams (architecture, class, sequence, workflow) |
