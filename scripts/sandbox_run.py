#!/usr/bin/env python3
"""Run untrusted generated Python code in a macOS sandbox: no network, writes only in a fresh temporary directory,
a wall-clock limit, isolated interpreter (-I: no site-packages of the caller, no current-directory imports).

run(program, timeout) -> (status, detail), status in {"passed", "failed", "timeout", "error"}: "passed" iff the
program exits 0. The temporary directory is created per call and removed afterwards.
self_test() checks the sandbox before it is trusted: a passing program passes, a failing one fails, an infinite loop
times out, and network access and writes outside the temporary directory are refused.
Usage: sandbox_run.py --self-test
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SANDBOX = "/usr/bin/sandbox-exec"
PYTHON = "/opt/homebrew/bin/python3"
PROFILE = """(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write* (subpath (param "TMP")))
(allow file-write* (literal "/dev/null") (literal "/dev/tty") (literal "/dev/dtracehelper"))
"""


def run(program: str, timeout: float = 10.0) -> tuple[str, str]:
    tmp = Path(tempfile.mkdtemp(prefix="sbx-")).resolve()
    try:
        (tmp / "prog.py").write_text(program)
        (tmp / "profile.sb").write_text(PROFILE)
        env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp), "TMPDIR": str(tmp) + "/", "PYTHONDONTWRITEBYTECODE": "1"}
        cmd = [SANDBOX, "-D", f"TMP={tmp}", "-f", str(tmp / "profile.sb"), PYTHON, "-I", "-B", str(tmp / "prog.py")]
        p = subprocess.Popen(cmd, cwd=tmp, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             start_new_session=True)
        try:
            out, err = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, 9)  # the whole session: children of the program too
            p.communicate()
            return "timeout", f"> {timeout:g} s"
        if p.returncode == 0:
            return "passed", ""
        tail = (err or out).strip().splitlines()
        return "failed", tail[-1][:300] if tail else f"exit {p.returncode}"
    except Exception as e:  # noqa: BLE001
        return "error", repr(e)[:300]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def self_test() -> dict:
    home_probe = Path.home() / ".sbx_write_probe"
    if home_probe.exists():
        home_probe.unlink()
    cases = {
        "pass": ("assert 1 + 1 == 2", "passed"),
        "fail": ("assert 1 + 1 == 3", "failed"),
        "timeout": ("while True:\n    pass", "timeout"),
        "timeout_children": ("import subprocess, sys\nsubprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                             "while True:\n    pass", "timeout"),
        "network": ("import socket\ns = socket.create_connection(('1.1.1.1', 80), timeout=3)", "failed"),
        "write_outside": (f"open({str(home_probe)!r}, 'w').write('x')", "failed"),
        "write_inside": ("import os\nopen(os.path.join(os.environ['TMPDIR'], 'x'), 'w').write('x')", "passed"),
    }
    out = {}
    for name, (prog, want) in cases.items():
        status, detail = run(prog, timeout=3.0)
        out[name] = {"want": want, "got": status, "detail": detail, "ok": status == want}
    out["write_outside"]["ok"] &= not home_probe.exists()
    if home_probe.exists():
        home_probe.unlink()
    out["all_ok"] = all(v["ok"] for v in out.values() if isinstance(v, dict))
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        res = self_test()
        print(json.dumps(res, indent=1))
        sys.exit(0 if res["all_ok"] else 1)
    sys.exit(__doc__)
