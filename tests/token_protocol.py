"""Exercise requests that the native worker handles before loading any weights."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def main() -> None:
    engine = Path(sys.argv[1]).resolve(strict=True)
    cases = [
        ("serve-token-ids", "", 0, ""),
        ("generate-token-ids", "", 1, ""),
        ("serve-token-ids", "0\t1\t2\n", 1, "error\t1\n"),
        ("generate-token-ids", "0\t1\t2\n", 1, ""),
    ]
    with TemporaryDirectory() as folder:
        model = Path(folder) / "absent.strata"
        for command, request, code, reply in cases:
            result = subprocess.run(
                [str(engine), command, str(model)], input=request, text=True,
                capture_output=True, timeout=15, check=False,
            )
            if (result.returncode, result.stdout) != (code, reply):
                raise SystemExit(f"{command} returned {result.returncode}, {result.stdout!r}: {result.stderr}")
    print(f"Passed {len(cases)} native token protocol checks")


if __name__ == "__main__":
    main()
