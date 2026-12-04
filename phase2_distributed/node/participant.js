// Participant Service (Phase 2, pull model).
//
// A gRPC client of the Coordinator. It keeps its data locally and repeatedly:
//   1. asks the Coordinator for a task       (GetTrainingTask)
//   2. trains locally on its private data
//   3. sends back only the result           (SubmitTrainingResult)
// It keeps running between experiments, so several experiments can run
// without restarting it.
//
// Usage: node participant.js --id A --data 10,10,10 [--coordinator localhost:50050] [--interval 1000] [--tls]
// Use --tls when the coordinator is behind a TLS proxy (e.g. a GitHub Codespaces forwarded port, port 443).

const path = require("path");
const grpc = require("@grpc/grpc-js");
const protoLoader = require("@grpc/proto-loader");

function parseArgs(argv) {
  const args = { id: "", data: "", coordinator: "localhost:50050", interval: "1000" };
  let tls = false;
  for (let i = 2; i < argv.length; i++) {
    const key = argv[i].replace(/^--/, "");
    if (key === "tls") { tls = true; continue; }
    if (key in args && argv[i + 1] !== undefined) args[key] = argv[++i];
  }
  const data = args.data.split(",").map((v) => Number(v.trim()));
  if (!args.id || !args.data || data.some((v) => !Number.isFinite(v))) {
    console.error(
      `Invalid arguments. Usage: node participant.js --id A --data 10,10,10 ` +
        `[--coordinator localhost:50050] [--interval 1000] [--tls]`
    );
    process.exit(1);
  }
  return { nodeId: args.id, data, coordinator: args.coordinator, tls, interval: Number(args.interval) || 1000 };
}

const { nodeId, data, coordinator, tls, interval } = parseArgs(process.argv);

const PROTO_PATH = path.resolve(__dirname, "../../proto/federated.proto");
const packageDef = protoLoader.loadSync(PROTO_PATH, {
  keepCase: true, longs: String, enums: String, defaults: true, oneofs: true,
});
const federated = grpc.loadPackageDefinition(packageDef).federated;
const client = new federated.Coordinator(
  coordinator,
  tls ? grpc.credentials.createSsl() : grpc.credentials.createInsecure()
);

const fmt = (values) => values.map((v) => Number(v.toFixed(4)));

// Simulated local training: move each global weight toward the mean of the local data.
function train(task) {
  const localMean = data.reduce((acc, v) => acc + v, 0) / data.length;
  const weights = task.global_weights.values.map((w) => w + task.learning_rate * (localMean - w));
  return {
    exp_id: task.exp_id,
    node_id: nodeId,
    round_num: task.round_num,
    weights: { values: weights },
    num_samples: data.length, // only the sample count leaves the participant, never the data
  };
}

// Promise wrapper with a deadline, so a call can never block forever.
function call(method, request) {
  const deadline = new Date(Date.now() + 5000);
  return new Promise((resolve, reject) =>
    client[method](request, { deadline }, (err, res) => (err ? reject(err) : resolve(res)))
  );
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let lastNotice = "";
function notice(message) {
  if (message !== lastNotice) console.log(`[Participant:${nodeId}] ${message}`);
  lastNotice = message;
}

async function loop() {
  console.log(
    `[Participant:${nodeId}] started | private data=[${data.join(", ")}] | coordinator=${coordinator} | polling every ${interval} ms`
  );
  for (;;) {
    try {
      const res = await call("GetTrainingTask", { node_id: nodeId });
      if (!res.has_task) {
        notice("registered, waiting for a training task...");
        await sleep(interval);
        continue;
      }
      const task = res.task;
      const update = train(task);
      console.log(
        `[Participant:${nodeId}] task ${task.exp_id} round ${task.round_num} ` +
          `(global=[${fmt(task.global_weights.values)}]) -> local=[${fmt(update.weights.values)}], samples=${update.num_samples}`
      );
      await call("SubmitTrainingResult", { update });
      lastNotice = "";
      console.log(`[Participant:${nodeId}] result submitted for ${task.exp_id} round ${task.round_num}`);
    } catch (err) {
      if (err.code === grpc.status.NOT_FOUND) notice("not registered yet, waiting for registration...");
      else if (err.code === grpc.status.UNAVAILABLE) notice(`coordinator unreachable at ${coordinator}, retrying...`);
      else notice(`error: ${grpc.status[err.code] || err.code} - ${err.details || err.message}`);
      await sleep(interval);
    }
  }
}

process.on("SIGINT", () => {
  console.log(`\n[Participant:${nodeId}] stopped`);
  process.exit(0);
});

loop();
