"""Experiment manager and aggregation (Phase 2, pull model).

Pure logic, no gRPC: experiments, rounds, training tasks, validation of results,
weighted FedAvg and round timeouts. The Coordinator gRPC server (coordinator.py)
calls this module and turns ExperimentError into gRPC status codes.
"""
import math
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import grpc
import federated_pb2 as pb


class ExperimentError(Exception):
    """A request the manager refuses, with the gRPC status code to return."""

    def __init__(self, code: grpc.StatusCode, message: str):
        super().__init__(message)
        self.code = code


def fmt(values) -> List[float]:
    return [round(v, 4) for v in values]


def fedavg_aggregate(updates: List[pb.ModelUpdate]) -> pb.ModelParameters:
    """Weighted Federated Averaging by participant num_samples."""
    total_samples = sum(u.num_samples for u in updates)
    if total_samples <= 0:
        raise ValueError("Total sample count across updates must be > 0.")
    num_weights = len(updates[0].weights.values)
    aggregated = [0.0] * num_weights
    for update in updates:
        factor = update.num_samples / total_samples
        for i in range(num_weights):
            aggregated[i] += update.weights.values[i] * factor
    return pb.ModelParameters(values=aggregated)


@dataclass
class RunState:
    """Bookkeeping for a RUNNING experiment (not sent over the wire)."""
    task: pb.RoundConfig                                       # task of the current round
    received: Dict[str, pb.ModelUpdate] = field(default_factory=dict)
    round_started: float = field(default_factory=time.monotonic)


class ExperimentManager:
    def __init__(self, round_timeout: float = 30.0):
        self._lock = threading.Lock()
        self._experiments: Dict[str, pb.Experiment] = {}
        self._runs: Dict[str, RunState] = {}
        self._round_timeout = round_timeout

    # ------------------------------------------------------------ used by the CLI RPCs
    def create(self, total_rounds: int, learning_rate: float) -> str:
        if total_rounds < 1:
            raise ExperimentError(grpc.StatusCode.INVALID_ARGUMENT, "total_rounds must be >= 1.")
        if not 0 < learning_rate <= 1:
            raise ExperimentError(grpc.StatusCode.INVALID_ARGUMENT, "learning_rate must be in (0, 1].")
        exp_id = f"exp-{uuid.uuid4().hex[:6]}"
        with self._lock:
            self._experiments[exp_id] = pb.Experiment(
                exp_id=exp_id, status=pb.CREATED, total_rounds=total_rounds,
                learning_rate=learning_rate, global_weights=pb.ModelParameters(values=[0.0]))
        print(f"[Coordinator] Created experiment '{exp_id}' "
              f"(rounds={total_rounds}, lr={learning_rate})")
        return exp_id

    def start(self, exp_id: str, node_ids: List[str]) -> None:
        with self._lock:
            exp = self._get(exp_id)
            if exp.status != pb.CREATED:
                raise ExperimentError(grpc.StatusCode.FAILED_PRECONDITION,
                                      f"Experiment '{exp_id}' is in state "
                                      f"{pb.ExperimentStatus.Name(exp.status)}.")
            if not node_ids:
                raise ExperimentError(grpc.StatusCode.FAILED_PRECONDITION,
                                      "Cannot start training with 0 registered participants.")
            exp.node_ids.extend(node_ids)                # participants assigned to this experiment
            exp.status = pb.RUNNING
            print(f"[Coordinator] Started '{exp_id}' with participants {list(exp.node_ids)}")
            self._open_round(exp, 1)

    def status(self, exp_id: str) -> pb.Experiment:
        with self._lock:
            snapshot = pb.Experiment()
            snapshot.CopyFrom(self._get(exp_id))
            return snapshot

    # ------------------------------------------------------------ used by the participant RPCs
    def next_task(self, node_id: str) -> Optional[pb.RoundConfig]:
        """The current task of a running experiment this participant still owes, or None."""
        with self._lock:
            for exp_id, run in self._runs.items():
                exp = self._experiments[exp_id]
                if node_id in exp.node_ids and node_id not in run.received:
                    task = pb.RoundConfig()
                    task.CopyFrom(run.task)
                    print(f"  -> Task sent to '{node_id}': {exp_id} round {task.round_num} "
                          f"(global={fmt(task.global_weights.values)})")
                    return task
        return None

    def submit(self, update: pb.ModelUpdate) -> None:
        with self._lock:
            exp = self._get(update.exp_id)
            run = self._runs.get(update.exp_id)
            if exp.status != pb.RUNNING or run is None:
                raise ExperimentError(grpc.StatusCode.FAILED_PRECONDITION,
                                      f"Experiment '{update.exp_id}' is not running.")
            if update.node_id not in exp.node_ids:
                raise ExperimentError(grpc.StatusCode.PERMISSION_DENIED,
                                      f"Participant '{update.node_id}' is not part of '{update.exp_id}'.")
            if update.round_num != run.task.round_num:
                raise ExperimentError(grpc.StatusCode.FAILED_PRECONDITION,
                                      f"Result for round {update.round_num}, but the current round is "
                                      f"{run.task.round_num}.")
            if update.node_id in run.received:
                raise ExperimentError(grpc.StatusCode.ALREADY_EXISTS,
                                      f"Participant '{update.node_id}' already submitted round "
                                      f"{update.round_num}.")
            if (len(update.weights.values) != len(run.task.global_weights.values)
                    or update.num_samples <= 0
                    or not all(math.isfinite(w) for w in update.weights.values)):
                raise ExperimentError(grpc.StatusCode.INVALID_ARGUMENT,
                                      f"Invalid result from participant '{update.node_id}'.")

            run.received[update.node_id] = update
            exp.updates_received = len(run.received)
            print(f"  <- Result from '{update.node_id}': {update.exp_id} round {update.round_num}, "
                  f"weights={fmt(update.weights.values)}, samples={update.num_samples} "
                  f"({len(run.received)}/{len(exp.node_ids)})")
            if len(run.received) == len(exp.node_ids):
                self._finish_round(exp, run)

    # ------------------------------------------------------------ called periodically by the server
    def check_timeouts(self) -> None:
        """Fail an experiment whose current round waits longer than the round timeout."""
        now = time.monotonic()
        with self._lock:
            for exp_id, run in list(self._runs.items()):
                if now - run.round_started > self._round_timeout:
                    exp = self._experiments[exp_id]
                    missing = [n for n in exp.node_ids if n not in run.received]
                    exp.status = pb.FAILED
                    exp.error = (f"Round {run.task.round_num} timed out after "
                                 f"{self._round_timeout:g}s: no result from {missing}.")
                    del self._runs[exp_id]
                    print(f"[Coordinator] Experiment '{exp_id}' FAILED: {exp.error}\n")

    # ------------------------------------------------------------ internals (lock held)
    def _get(self, exp_id: str) -> pb.Experiment:
        exp = self._experiments.get(exp_id)
        if exp is None:
            raise ExperimentError(grpc.StatusCode.NOT_FOUND, f"Experiment '{exp_id}' not found.")
        return exp

    def _open_round(self, exp: pb.Experiment, round_num: int) -> None:
        exp.current_round = round_num
        exp.updates_received = 0
        task = pb.RoundConfig(exp_id=exp.exp_id, round_num=round_num,
                              learning_rate=exp.learning_rate,
                              global_weights=exp.global_weights)
        self._runs[exp.exp_id] = RunState(task=task)
        print(f"[Coordinator] --- {exp.exp_id} | Round {round_num}/{exp.total_rounds} "
              f"(global={fmt(exp.global_weights.values)}): task available for {list(exp.node_ids)}")

    def _finish_round(self, exp: pb.Experiment, run: RunState) -> None:
        updates = [run.received[n] for n in exp.node_ids]
        new_global = fedavg_aggregate(updates)
        exp.global_weights.CopyFrom(new_global)
        exp.rounds.append(pb.RoundSummary(round_num=run.task.round_num, updates=updates,
                                          global_weights=new_global))
        print(f"[Coordinator] Round {run.task.round_num} aggregated -> global={fmt(new_global.values)}")
        if run.task.round_num < exp.total_rounds:
            self._open_round(exp, run.task.round_num + 1)
        else:
            exp.status = pb.COMPLETED
            del self._runs[exp.exp_id]
            print(f"[Coordinator] Experiment '{exp.exp_id}' COMPLETED, "
                  f"global model = {fmt(new_global.values)}\n")
