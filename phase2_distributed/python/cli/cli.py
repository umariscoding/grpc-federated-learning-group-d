"""Management Client (Phase 2): a gRPC client of the Coordinator.

Usage: python cli.py [coordinator_address]     (default localhost:50050)
"""
import os
import sys
import time

import grpc

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "generated"))
import federated_pb2 as pb
import federated_pb2_grpc as rpc

HELP = """Commands:
  register <node_id>             register a participant (start it with the same --id)
  list                           list registered participants
  create <rounds> <lr>           create an experiment, e.g. create 2 0.5
  start <exp_id>                 start training (returns immediately)
  status <exp_id>                show status and results
  watch <exp_id>                 poll the status until COMPLETED or FAILED
  help | exit"""


def fmt(values):
    return [round(v, 4) for v in values]


def print_experiment(exp: pb.Experiment) -> None:
    status = pb.ExperimentStatus.Name(exp.status)
    progress = (f" | Results: {exp.updates_received}/{len(exp.node_ids)}"
                if exp.status == pb.RUNNING else "")
    print(f"Experiment {exp.exp_id} | Status: {status} | Round: {exp.current_round}/{exp.total_rounds}"
          f"{progress} | Nodes: {list(exp.node_ids)} | Global Weights: {fmt(exp.global_weights.values)}")
    if exp.error:
        print(f"  Error: {exp.error}")
    for r in exp.rounds:
        updates = ", ".join(f"{u.node_id}={fmt(u.weights.values)}" for u in r.updates)
        print(f"  - Round {r.round_num}: global={fmt(r.global_weights.values)} (updates: {updates})")


def run_cli(target: str = "localhost:50050") -> None:
    print(f"=== Federated Learning Management CLI (coordinator: {target}) ===")
    print(HELP)
    with grpc.insecure_channel(target) as channel:
        stub = rpc.CoordinatorStub(channel)
        while True:
            try:
                parts = input("\nfl-grpc> ").split()
                if not parts:
                    continue
                cmd, args = parts[0].lower(), parts[1:]

                if cmd == "register" and len(args) == 1:
                    resp = stub.RegisterParticipant(
                        pb.RegisterParticipantRequest(node=pb.NodeInfo(node_id=args[0])), timeout=5)
                    print(f"[OK] {resp.message}")
                elif cmd == "list" and not args:
                    resp = stub.ListParticipants(pb.ListParticipantsRequest(), timeout=5)
                    print("\n".join(f"  - {n.node_id}" for n in resp.nodes) or "No participants registered.")
                elif cmd == "create" and len(args) <= 2:
                    rounds = int(args[0]) if args else 1
                    lr = float(args[1]) if len(args) > 1 else 1.0
                    resp = stub.CreateExperiment(
                        pb.CreateExperimentRequest(total_rounds=rounds, learning_rate=lr), timeout=5)
                    print(f"[OK] Created experiment: {resp.exp_id}")
                elif cmd == "start" and len(args) == 1:
                    resp = stub.StartTraining(pb.StartTrainingRequest(exp_id=args[0]), timeout=5)
                    print(f"[OK] Status: {pb.ExperimentStatus.Name(resp.status)}")
                elif cmd == "status" and len(args) == 1:
                    print_experiment(stub.GetTrainingStatus(
                        pb.GetTrainingStatusRequest(exp_id=args[0]), timeout=5))
                elif cmd == "watch" and len(args) == 1:
                    while True:
                        exp = stub.GetTrainingStatus(pb.GetTrainingStatusRequest(exp_id=args[0]), timeout=5)
                        print_experiment(exp)
                        if exp.status in (pb.COMPLETED, pb.FAILED):
                            break
                        time.sleep(1)
                elif cmd == "help":
                    print(HELP)
                elif cmd == "exit":
                    break
                else:
                    print("Invalid command syntax. Type 'help'.")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            except grpc.RpcError as err:
                print(f"[gRPC Error | {err.code().name}] {err.details()}")
            except ValueError as exc:
                print(f"[Error] {exc}")


if __name__ == "__main__":
    run_cli(sys.argv[1] if len(sys.argv) > 1 else "localhost:50050")
