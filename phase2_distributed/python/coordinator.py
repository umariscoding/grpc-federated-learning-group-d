"""Coordinator Service (Phase 2, pull model): gRPC server and participant registry.

The coordinator is the only gRPC server. The Management Client (CLI) and the
Participants are its clients:

- CLI:          RegisterParticipant, ListParticipants, CreateExperiment,
                StartTraining, GetTrainingStatus
- Participants: GetTrainingTask (ask for work), SubmitTrainingResult (send the result)

This file holds the gRPC layer and the participant registry. Experiments, rounds,
validation and aggregation live in experiment_manager.py; their errors are turned
into gRPC status codes here.

Usage:  python coordinator.py [--port 50050] [--round-timeout 30]
"""
import threading
from typing import Dict

import grpc
import federated_pb2 as pb
import federated_pb2_grpc as rpc
from experiment_manager import ExperimentError, ExperimentManager


class CoordinatorServicer(rpc.CoordinatorServicer):
    def __init__(self, round_timeout: float = 30.0):
        self._lock = threading.Lock()
        self._nodes: Dict[str, pb.NodeInfo] = {}           # participant registry (no data)
        self._manager = ExperimentManager(round_timeout)
        self._stop = threading.Event()
        threading.Thread(target=self._watch_timeouts, daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def _watch_timeouts(self) -> None:
        while not self._stop.wait(0.2):
            self._manager.check_timeouts()

    @staticmethod
    def _call(context, fn, *args):
        """Run a manager operation, turning ExperimentError into a gRPC status code."""
        try:
            return fn(*args)
        except ExperimentError as err:
            context.abort(err.code, str(err))

    # ------------------------------------------------------------ registry (Management Client)
    def RegisterParticipant(self, request, context):
        node = request.node
        if not node.node_id:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "node_id is required.")
        with self._lock:
            if node.node_id in self._nodes:
                context.abort(grpc.StatusCode.ALREADY_EXISTS,
                              f"Participant '{node.node_id}' is already registered.")
            self._nodes[node.node_id] = pb.NodeInfo(node_id=node.node_id, address=node.address)
            count = len(self._nodes)
        msg = f"Registered participant '{node.node_id}' (total={count})"
        print(f"[Coordinator] {msg}")
        return pb.RegisterParticipantResponse(message=msg)

    def ListParticipants(self, request, context):
        with self._lock:
            return pb.ListParticipantsResponse(nodes=list(self._nodes.values()))

    # ------------------------------------------------------------ experiments (Management Client)
    def CreateExperiment(self, request, context):
        exp_id = self._call(context, self._manager.create, request.total_rounds, request.learning_rate)
        return pb.CreateExperimentResponse(exp_id=exp_id)

    def StartTraining(self, request, context):
        with self._lock:
            node_ids = list(self._nodes)
        self._call(context, self._manager.start, request.exp_id, node_ids)
        return pb.StartTrainingResponse(status=pb.RUNNING)

    def GetTrainingStatus(self, request, context):
        return self._call(context, self._manager.status, request.exp_id)
