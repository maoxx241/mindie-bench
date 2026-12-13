"""Check a generated plugin and its actual unified MCP process in one source checkout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mindie_bench.host_acceptance.source import CATALOGS, source_acceptance
from mindie_bench.io import write_json


def add_host_accept_subparser(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser("host-accept", help="verify generated unified MCP surfaces")
    parser.add_argument("--agent-root", type=Path, required=True, help="MindIE-Agent source checkout")
    parser.add_argument("--host", required=True, choices=sorted(CATALOGS))
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--output", type=Path)


def dispatch_host_accept(args: argparse.Namespace) -> int:
    report = source_acceptance(args.agent_root, args.host, args.timeout)
    if args.output:
        write_json(args.output, report, exclusive=True)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0
