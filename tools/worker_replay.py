"""Record or replay Rooflang worker replies, to time the engine alone.

Put this script in front of the worker command of a Tier-2 config:

    command = ["<venv>/bin/python3", "tools/worker_replay.py", "<venv>/bin/python3", "<worker.py>"]

REPLAY_MODE=record runs the real worker and stores each reply by worker
instance (from the init request) and call index; replay (default) serves
them back and aborts if a request differs from the recorded one, so a
replayed engine provably sees the same inputs. Wall-profile requests carry
an extra flag, so record and replay with the same engine options.

    REPLAY_MODE=record REPLAY_DIR=<dir> simthesizer --config c.toml ...
    REPLAY_DIR=<dir> simthesizer --config c.toml ...      (engine time only)

Used for SIM-PERF-1 (docs/changes/SIM-PERF-1.md).
"""
import hashlib
import json
import os
import subprocess
import sys


def main():
    folder = os.environ["REPLAY_DIR"]
    os.makedirs(folder, exist_ok=True)
    record = os.environ.get("REPLAY_MODE") == "record"
    worker, tag = None, None
    for index, line in enumerate(sys.stdin):
        if index == 0:
            request = json.loads(line)
            tag = f"{request.get('instance_id')}-{request.get('stage')}"
        digest = hashlib.sha256(line.encode()).hexdigest()[:24]
        path = os.path.join(folder, f"{tag}-{index:05d}")
        if record:
            if worker is None:
                worker = subprocess.Popen(sys.argv[1:], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          text=True, bufsize=1)
            worker.stdin.write(line)
            worker.stdin.flush()
            reply = worker.stdout.readline()
            with open(path, "w") as f:
                f.write(reply)
            with open(path + ".req", "w") as f:
                f.write(digest)
        else:
            try:
                with open(path) as f:
                    reply = f.read()
                with open(path + ".req") as f:
                    expected = f.read()
            except FileNotFoundError:
                sys.exit(f"replay: no recorded reply {path}")
            if index > 0 and expected != digest:            # init carries per-run paths
                sys.exit(f"replay: request {path} differs from the recording")
        sys.stdout.write(reply)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
