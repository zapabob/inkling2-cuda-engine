"""Regression for a real SQ-10 response obtained from the Strata CUDA reference."""

import argparse
from pathlib import Path
import subprocess


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    engine = args.engine.resolve(strict=True)
    model = args.model.resolve(strict=True)
    if not (model.is_file() and model.suffix == ".strata"):
        raise SystemExit("Expected the original SC117 .strata weights")

    # Strata answered the English arithmetic prompt with 19 ("4"), then 200010
    # (end of turn). Leave room for more tokens to catch repeated punctuation.
    inputs = (
        "200002,200004,34182,279,154554,150628,25,220,15,200010,200000,200004,1775,"
        "149884,220,17,196986,220,17,30,154710,149899,150130,149876,153297,13,200010,200001,200004"
    )
    result = subprocess.run([str(engine), "generate-token-ids", str(model)],
                            input=f"8\t200006,200010,199999\t{inputs}\n", text=True,
                            stdout=subprocess.PIPE, timeout=600, check=True,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    actual = result.stdout.rstrip("\r\n")
    if actual != "stop\t19":
        raise SystemExit(f"SQ-10 reference mismatch: expected token 19 followed by a stop, received {actual!r}")
    request = f"8\t200006,200010,199999\t{inputs}\n"
    # Place a different sequence between the two identical prompts to detect
    # convolution or KV state leaking from one client to the next.
    different = "1\t199999\t200002,15,17,19,21\n"
    # Force an out-of-argmax prefix and then offer the reference digit as one
    # of two branches. The same worker must still answer unconstrained requests.
    forced = f"1\t199999\t{inputs}\t18\n"
    branched = f"1\t199999\t{inputs}\t18;19\n"
    with subprocess.Popen([str(engine), "serve-token-ids", str(model), "--context", "131072"], text=True,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as resident:
        try:
            output, _ = resident.communicate("warmup\n" + request + different + forced + branched + request, timeout=600)
        except subprocess.TimeoutExpired:
            resident.kill()
            resident.communicate()
            raise
    lines = output.splitlines()
    if (resident.returncode or len(lines) != 6 or lines[0] != "ready" or lines[1] != actual or
            lines[3:] != ["length\t18", "length\t19", actual] or not lines[2].startswith(("length\t", "stop\t"))):
        raise SystemExit(f"Resident response mismatch on {model.name}: {lines!r}")
    print(f"{model.name}: one-shot and 131072-context resident CUDA reference responses passed")


if __name__ == "__main__":
    main()
