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
import argparse
import os
import sys
import threading
from concurrent import futures
from typing import Dict

import grpc

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "generated"))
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

    # ------------------------------------------------------------ training (Participants)
    def GetTrainingTask(self, request, context):
        with self._lock:
            registered = request.node_id in self._nodes
        if not registered:
            context.abort(grpc.StatusCode.NOT_FOUND,
                          f"Participant '{request.node_id}' is not registered.")
        task = self._manager.next_task(request.node_id)
        if task is None:
            return pb.GetTrainingTaskResponse(has_task=False)
        return pb.GetTrainingTaskResponse(has_task=True, task=task)

    def SubmitTrainingResult(self, request, context):
        self._call(context, self._manager.submit, request.update)
        return pb.SubmitTrainingResultResponse(message="Result accepted.")


def serve(port: int = 50050, round_timeout: float = 30.0, tls_cert: str = "", tls_key: str = "") -> None:
    servicer = CoordinatorServicer(round_timeout=round_timeout)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
    rpc.add_CoordinatorServicer_to_server(servicer, server)
    if tls_cert and tls_key:
        # TLS mode: needed behind proxies that speak HTTPS/HTTP2 to the backend (e.g. Codespaces).
        with open(tls_key, "rb") as k, open(tls_cert, "rb") as c:
            creds = grpc.ssl_server_credentials([(k.read(), c.read())])
        server.add_secure_port(f"0.0.0.0:{port}", creds)
    else:
        server.add_insecure_port(f"0.0.0.0:{port}")
    server.start()
    print(f"[Coordinator] gRPC server listening on localhost:{port} "
          f"({'TLS' if tls_cert else 'plaintext'}, round timeout {round_timeout:g}s)...")
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        servicer.stop()
        server.stop(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Federated learning coordinator (gRPC server)")
    parser.add_argument("--port", type=int, default=50050)
    parser.add_argument("--round-timeout", type=float, default=30.0,
                        help="seconds to wait for all results of a round before failing")
    parser.add_argument("--tls-cert", default="", help="PEM certificate; enables TLS with --tls-key")
    parser.add_argument("--tls-key", default="", help="PEM private key")
    args = parser.parse_args()
    serve(args.port, args.round_timeout, args.tls_cert, args.tls_key)
