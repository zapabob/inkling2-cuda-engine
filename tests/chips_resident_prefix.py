"""Compare a CHiPS candidate with the released engine at 131K using local model weights."""

import argparse
import os
from pathlib import Path
import re
import subprocess

PROMPT = "200002,15,17,19,21"


def exercise(executable, model, frames, cache):
    env = {**os.environ, "INKLING2_PROMPT_PREFIX_CACHE": str(int(cache))}
    run = subprocess.run(
        [str(executable), "serve-token-ids", str(model), "--context", "131072"],
        input="warmup\n" + "\n".join(frames) + "\n", text=True, capture_output=True,
        env=env, timeout=900, check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if run.returncode:
        raise RuntimeError(f"{executable} exited with {run.returncode}: {run.stderr[-3000:]}")
    replies = run.stdout.splitlines()
    if len(replies) != len(frames) + 1 or replies[0] != "ready":
        raise RuntimeError(f"Unexpected worker output: {replies!r}")
    if "[AmpereHead]" not in run.stderr:
        raise RuntimeError("The two-GPU CHiPS fixture needs an active sm_86 companion")
    return replies, [int(n) for n in re.findall(r"reused_prefix=(\d+)", run.stderr)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "candidate", "model"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    base = f"4\t200006,200010,199999\t{PROMPT}"
    changed = PROMPT[:-2] + "22"
    extension = f"2\t199999\t{changed},23,24"
    frames = [
        base, base, f"1\t199999\t{PROMPT}\t18;19",
        f"2\t199999\t{changed}", extension, extension,
        "2\t199999\t200002,15", base, "adapter\tdeactivate", base,
        # On this fixture the first unconstrained token is 68014. A full reply
        # budget can cross the sliding window even when this stop fires at once.
        f"1024\t68014\t{PROMPT}", base,
    ]
    reference, _ = exercise(args.reference.resolve(), args.model.resolve(), frames, False)
    if reference[1] != "length\t68014,220,150644,220" or reference[-2] != "stop\t":
        raise RuntimeError(f"Unexpected reference fixture: {reference!r}")
    actual, hits = exercise(args.candidate.resolve(), args.model.resolve(), frames, True)
    if actual != reference:
        raise RuntimeError(f"Token output mismatch: expected {reference!r}, got {actual!r}")
    # The shortened prompt leaves a one-token checkpoint shared with the next prompt.
    expected_hits = [0, 4, 4, 4, 4, 6, 0, 1, 0, 0, 0]
    if hits != expected_hits:
        raise RuntimeError(f"Unexpected reused prefix lengths: {hits!r}")
    print(f"{len(hits)} CHiPS generations matched the reference including all token IDs and finish reasons")
    print(f"Prefix lengths: {hits}")


if __name__ == "__main__":
    main()
