"""Command-line entry point for install / test / run / data / figures.

Examples (from the repository root):
    python manage.py install              # pip install -r requirements.txt
    python manage.py install --optional   # plus the optional method backends
    python manage.py test                 # static + smoke tests
    python manage.py test --e2e           # also the small end-to-end run
    python manage.py run --dataset sonar --methods variance mrmr
    python manage.py data --status
    python manage.py figures --list
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def _call(args):
    cmd = [PY] + args
    print("$ " + " ".join(cmd))
    subprocess.check_call(cmd, cwd=ROOT)


def cmd_install(args):
    _call(["-m", "pip", "install", "--upgrade", "pip"])
    _call(["-m", "pip", "install", "-r", os.path.join(ROOT, "requirements.txt")])
    if args.optional:
        _call(["-m", "pip", "install", "-r",
               os.path.join(ROOT, "requirements-optional.txt")])
    _call(["data/prepare.py", "--status"])


def cmd_test(args):
    env = dict(os.environ)
    if args.e2e:
        env["RUN_E2E"] = "1"
    cmd = [PY, "-m", "unittest", "discover", "-s", "tests", "-v"]
    print("$ " + " ".join(cmd))
    subprocess.check_call(cmd, cwd=ROOT, env=env)


def cmd_run(args):
    _call(["run.py"] + args.passthrough)


def cmd_data(args):
    _call(["data/prepare.py"] + args.passthrough)


def cmd_figures(args):
    _call([os.path.join("paper", "final_assets", "build.py")] + args.passthrough)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Repository management")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("install", help="install the Python dependencies")
    p.add_argument("--optional", action="store_true",
                   help="also install the optional method backends")
    p.set_defaults(func=cmd_install)

    p = sub.add_parser("test", help="run the test suite")
    p.add_argument("--e2e", action="store_true",
                   help="also run the small end-to-end experiment")
    p.set_defaults(func=cmd_test)

    p = sub.add_parser("run", help="run the experiment (passes arguments to run.py)")
    p.add_argument("passthrough", nargs=argparse.REMAINDER)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("data", help="prepare datasets (passes arguments to data/prepare.py)")
    p.add_argument("passthrough", nargs=argparse.REMAINDER)
    p.set_defaults(func=cmd_data)

    p = sub.add_parser("figures", help="build figures and tables")
    p.add_argument("passthrough", nargs=argparse.REMAINDER)
    p.set_defaults(func=cmd_figures)

    args, extra = ap.parse_known_args(argv)
    if extra:
        args.passthrough = extra + list(getattr(args, "passthrough", []))
    args.func(args)


if __name__ == "__main__":
    main()
