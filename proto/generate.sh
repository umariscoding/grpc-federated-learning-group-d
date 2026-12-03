#!/usr/bin/env bash
# Regenerates the Python gRPC stubs from federated.proto into one shared
# location that both the coordinator and the CLI import (each adds it to
# sys.path at startup). Run this after editing federated.proto.
#
#   pip install grpcio grpcio-tools
#   bash proto/generate.sh
set -euo pipefail
cd "$(dirname "$0")/.."

DEST="phase2_distributed/python/generated"
mkdir -p "$DEST"
python3 -m grpc_tools.protoc -I proto \
  --python_out="$DEST" \
  --pyi_out="$DEST" \
  --grpc_python_out="$DEST" \
  proto/federated.proto
echo "generated stubs in $DEST/"
