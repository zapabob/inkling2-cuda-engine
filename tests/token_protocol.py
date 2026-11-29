"""Exercise requests that the native worker handles before loading any weights."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def main() -> None:
    engine = Path(sys.argv[1]).resolve(strict=True)
    cases = [
        ("serve-token-ids", "", 0, ""),
        ("serve-token-ids", "adapter\tactivate\n", 0, "adapter\terr\tload the base model before activation\n"),
        ("serve-token-ids", "adapter\trollback\n", 0, "adapter\terr\tload the base model before rollback\n"),
        ("serve-token-ids", "adapter\tstatus\n", 0,
         "adapter\tstatus\tloaded=0,active=0,device_ready=0,rank=0,hidden_dim=0,steps=0\n"),
        ("generate-token-ids", "", 1, ""),
        ("serve-token-ids", "0\t1\t2\n", 1, "error\t1\n"),
        ("serve-token-ids", "1024\t1\t2\n", 2, "error\t2\n"),
        ("serve-token-ids", "1025\t1\t2\n", 1, "error\t1\n"),
        ("generate-token-ids", "0\t1\t2\n", 1, ""),
        ("serve-token-ids", "8\t1\t2\t3,4;3,5\n", 2, "error\t2\n"),
        ("serve-token-ids", "8\t1\t2\t3;3,4\n", 1, "error\t1\n"),
        ("serve-token-ids", "8\t1\t2\t3;3\n", 1, "error\t1\n"),
        ("serve-token-ids", "8\t1\t2\t3;\n", 1, "error\t1\n"),
    ]
    with TemporaryDirectory() as folder:
        model = Path(folder) / "absent.strata"
        for command, request, code, reply in cases:
            result = subprocess.run(
                [str(engine), command, str(model)], input=request, text=True,
                capture_output=True, timeout=15, check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if (result.returncode, result.stdout) != (code, reply):
                raise SystemExit(f"{command} returned {result.returncode}, {result.stdout!r}: {result.stderr}")
        for count, expected in [(131071, 2), (131072, 1)]:
            # An accepted frame reaches the deliberately absent model (load error 2).
            request = "1\t1\t" + ",".join(["199999"] * count) + "\n"
            result = subprocess.run([str(engine), "serve-token-ids", str(model), "--context", "131072"],
                                    input=request, text=True, capture_output=True, timeout=30, check=False,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if (result.returncode, result.stdout) != (expected, f"error\t{expected}\n"):
                raise SystemExit(f"Wrong result at {count} input tokens: {result.returncode}, {result.stdout!r}")
    print(f"Passed {len(cases) + 2} native token protocol checks")


if __name__ == "__main__":
    main()
