"""Integration tests for Phase 2 (pull model).

Each test starts a real gRPC Coordinator server and real Node.js participants as
separate processes. The participants poll the Coordinator (GetTrainingTask) and
send their results (SubmitTrainingResult); the test talks to the Coordinator
through its gRPC stub, exactly like the CLI.

Run from the project root (venv active):  python -m unittest tests.test_phase2 -v
"""
import contextlib
import io
import os
import subprocess
import sys
import time
import unittest
from concurrent import futures

import grpc

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "phase2_distributed", "python", "generated"))
sys.path.insert(0, os.path.join(ROOT, "phase2_distributed", "python", "coordinator"))
import federated_pb2 as pb  # noqa: E402
import federated_pb2_grpc as rpc  # noqa: E402
from coordinator import CoordinatorServicer  # noqa: E402

PARTICIPANT_JS = os.path.join(ROOT, "phase2_distributed", "node", "participant.js")


class Phase2Test(unittest.TestCase):
    ROUND_TIMEOUT = 3.0

    def setUp(self):
        self.procs = []
        self._quiet = contextlib.redirect_stdout(io.StringIO())   # hide coordinator prints
        self._quiet.__enter__()
        self.servicer = CoordinatorServicer(round_timeout=self.ROUND_TIMEOUT)
        self.server = grpc.server(futures.ThreadPoolExecutor(max_workers=10))
        rpc.add_CoordinatorServicer_to_server(self.servicer, self.server)
        self.port = self.server.add_insecure_port("127.0.0.1:0")
        self.server.start()
        self.channel = grpc.insecure_channel(f"127.0.0.1:{self.port}")
        self.stub = rpc.CoordinatorStub(self.channel)

    def tearDown(self):
        for p in self.procs:
            p.kill()
            p.wait()
        self.channel.close()
        self.servicer.stop()
        self.server.stop(0)
        self._quiet.__exit__(None, None, None)

    # ---------------------------------------------------------------- helpers
    def start_participant(self, node_id, data):
        proc = subprocess.Popen(
            ["node", PARTICIPANT_JS, "--id", node_id, "--data", data,
             "--coordinator", f"127.0.0.1:{self.port}", "--interval", "100"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.procs.append(proc)
        return proc

    def add_participant(self, node_id, data):
        """Start a participant process and register it, like the demo does."""
        proc = self.start_participant(node_id, data)
        self.register(node_id)
        return proc

    def register(self, node_id):
        return self.stub.RegisterParticipant(
            pb.RegisterParticipantRequest(node=pb.NodeInfo(node_id=node_id)))

    def create(self, rounds=1, lr=1.0):
        return self.stub.CreateExperiment(
            pb.CreateExperimentRequest(total_rounds=rounds, learning_rate=lr)).exp_id

    def start(self, exp_id):
        return self.stub.StartTraining(pb.StartTrainingRequest(exp_id=exp_id))

    def status(self, exp_id):
        return self.stub.GetTrainingStatus(pb.GetTrainingStatusRequest(exp_id=exp_id))

    def wait_finished(self, exp_id, timeout=20):
        deadline = time.time() + timeout
        while time.time() < deadline:
            exp = self.status(exp_id)
            if exp.status in (pb.COMPLETED, pb.FAILED):
                return exp
            time.sleep(0.05)
        self.fail("experiment did not finish in time")

    def run_experiment(self, rounds=1, lr=1.0):
        exp_id = self.create(rounds, lr)
        self.start(exp_id)
        return self.wait_finished(exp_id)

    def submit(self, **fields):
        update = dict(exp_id="", node_id="", round_num=1, num_samples=1, values=[1.0])
        update.update(fields)
        values = update.pop("values")
        return self.stub.SubmitTrainingResult(pb.SubmitTrainingResultRequest(
            update=pb.ModelUpdate(weights=pb.ModelParameters(values=values), **update)))

    def assert_code(self, code, fn, *args, **kwargs):
        with self.assertRaises(grpc.RpcError) as cm:
            fn(*args, **kwargs)
        self.assertEqual(cm.exception.code(), code)

    # ---------------------------------------------------------------- scenario
    def test_demo_scenario_two_participants(self):
        self.add_participant("A", "10,10,10")
        self.add_participant("B", "30,30,30")
        exp = self.run_experiment()
        self.assertEqual(exp.status, pb.COMPLETED)
        self.assertEqual(list(exp.node_ids), ["A", "B"])
        self.assertAlmostEqual(exp.global_weights.values[0], 20.0)
        self.assertEqual({u.node_id: u.weights.values[0] for u in exp.rounds[0].updates},
                         {"A": 10.0, "B": 30.0})

    def test_spec_example_three_participants(self):
        for node_id, data in [("A", "10"), ("B", "20"), ("C", "30")]:
            self.add_participant(node_id, data)
        self.assertAlmostEqual(self.run_experiment().global_weights.values[0], 20.0)

    def test_weighted_average(self):
        self.add_participant("A", "10")
        self.add_participant("B", "40,40,40")
        self.assertAlmostEqual(self.run_experiment().global_weights.values[0], 32.5)

    def test_multi_round_matches_monolith(self):
        self.add_participant("A", "10")
        self.add_participant("B", "40,40,40")
        exp = self.run_experiment(rounds=2, lr=0.5)
        self.assertEqual([round(r.global_weights.values[0], 4) for r in exp.rounds], [16.25, 24.375])

    def test_participant_started_before_registration(self):
        self.start_participant("A", "10")
        time.sleep(0.5)                        # it polls, is told it is not registered, keeps waiting
        self.register("A")
        self.assertEqual(self.run_experiment().status, pb.COMPLETED)

    def test_participants_serve_several_experiments(self):
        self.add_participant("A", "10")
        self.assertEqual(self.run_experiment().status, pb.COMPLETED)
        self.assertEqual(self.run_experiment().status, pb.COMPLETED)

    def test_start_returns_running_and_progress_is_visible(self):
        self.register("A")                     # registered but not running: no results arrive
        exp_id = self.create()
        self.assertEqual(self.start(exp_id).status, pb.RUNNING)
        exp = self.status(exp_id)
        self.assertEqual((exp.status, exp.current_round, exp.updates_received), (pb.RUNNING, 1, 0))

    # ---------------------------------------------------------------- task protocol
    def test_task_is_given_once_per_round(self):
        self.register("A")
        exp_id = self.create()
        self.assertFalse(self.stub.GetTrainingTask(pb.GetTrainingTaskRequest(node_id="A")).has_task)
        self.start(exp_id)
        res = self.stub.GetTrainingTask(pb.GetTrainingTaskRequest(node_id="A"))
        self.assertTrue(res.has_task)
        self.assertEqual((res.task.exp_id, res.task.round_num), (exp_id, 1))
        self.submit(exp_id=exp_id, node_id="A", values=[7.0])
        self.assertFalse(self.stub.GetTrainingTask(pb.GetTrainingTaskRequest(node_id="A")).has_task)
        self.assertAlmostEqual(self.status(exp_id).global_weights.values[0], 7.0)

    def test_unregistered_participant_gets_no_task(self):
        self.assert_code(grpc.StatusCode.NOT_FOUND, self.stub.GetTrainingTask,
                         pb.GetTrainingTaskRequest(node_id="ghost"))

    def test_invalid_submissions_are_rejected(self):
        self.register("A")
        self.register("B")
        exp_id = self.create()
        self.start(exp_id)
        self.assert_code(grpc.StatusCode.NOT_FOUND, self.submit, exp_id="exp-nope", node_id="A")
        self.assert_code(grpc.StatusCode.PERMISSION_DENIED, self.submit, exp_id=exp_id, node_id="Z")
        self.assert_code(grpc.StatusCode.FAILED_PRECONDITION, self.submit,
                         exp_id=exp_id, node_id="A", round_num=2)
        for bad in [dict(values=[1.0, 2.0]), dict(num_samples=0), dict(values=[float("nan")])]:
            with self.subTest(bad=bad):
                self.assert_code(grpc.StatusCode.INVALID_ARGUMENT, self.submit,
                                 exp_id=exp_id, node_id="A", **bad)
        self.submit(exp_id=exp_id, node_id="A")
        self.assert_code(grpc.StatusCode.ALREADY_EXISTS, self.submit, exp_id=exp_id, node_id="A")
        self.assertEqual(self.status(exp_id).updates_received, 1)

    def test_submission_to_finished_experiment_is_rejected(self):
        self.register("A")
        exp_id = self.create()
        self.start(exp_id)
        self.submit(exp_id=exp_id, node_id="A")
        self.assertEqual(self.status(exp_id).status, pb.COMPLETED)
        self.assert_code(grpc.StatusCode.FAILED_PRECONDITION, self.submit, exp_id=exp_id, node_id="A")

    # ---------------------------------------------------------------- errors
    def test_duplicate_registration(self):
        self.register("A")
        self.assert_code(grpc.StatusCode.ALREADY_EXISTS, self.register, "A")

    def test_invalid_experiment_parameters(self):
        for rounds, lr in [(0, 1.0), (1, 0.0), (1, -1.0), (1, 5.0), (1, float("nan"))]:
            with self.subTest(rounds=rounds, lr=lr):
                self.assert_code(grpc.StatusCode.INVALID_ARGUMENT, self.create, rounds, lr)

    def test_unknown_experiment(self):
        self.assert_code(grpc.StatusCode.NOT_FOUND, self.status, "exp-nope")
        self.assert_code(grpc.StatusCode.NOT_FOUND, self.start, "exp-nope")

    def test_start_without_participants(self):
        self.assert_code(grpc.StatusCode.FAILED_PRECONDITION, self.start, self.create())

    def test_cannot_start_twice(self):
        self.add_participant("A", "10")
        exp = self.run_experiment()
        self.assert_code(grpc.StatusCode.FAILED_PRECONDITION, self.start, exp.exp_id)

    def test_missing_participant_times_out(self):
        self.add_participant("A", "10")
        self.register("B")                     # registered but never started
        exp = self.run_experiment()
        self.assertEqual(exp.status, pb.FAILED)
        self.assertIn("timed out", exp.error)
        self.assertIn("'B'", exp.error)

    def test_participant_crash_fails_experiment(self):
        self.add_participant("A", "10")
        self.add_participant("B", "20").kill()
        exp = self.run_experiment()
        self.assertEqual(exp.status, pb.FAILED)
        self.assertIn("no result from ['B']", exp.error)

    def test_participant_rejects_invalid_data(self):
        result = subprocess.run(["node", PARTICIPANT_JS, "--id", "X", "--data", "10,abc"],
                                capture_output=True, text=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Invalid arguments", result.stderr)


if __name__ == "__main__":
    unittest.main()
