#!/bin/sh
# splatteR container entry: the full app (default), or a GPU node for another splatteR
# server (SPLATTER_ROLE=node, needs SPLATTER_NODE_TOKEN).
set -e
if [ "${SPLATTER_ROLE:-server}" = "node" ]; then
  exec uvicorn backend.app.node:app --host 0.0.0.0 --port "${SPLATTER_NODE_PORT:-8790}"
fi
exec uvicorn backend.app.main:app --host 0.0.0.0 --port 8080
