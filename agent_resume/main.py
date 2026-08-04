"""`modern-recruiter` — single CLI entry point, dispatches to subcommands."""

from __future__ import annotations

import argparse
import sys
from typing import Any, Callable

from resume_rag import config


def _ingest_main(argv: list[str]) -> int:
    from resume_rag.ingest import main as real_main

    return real_main(argv)


def _chat_main(argv: list[str]) -> int:
    from resume_rag.chat import main as real_main

    return real_main(argv)


def _mcp_main(argv: list[str]) -> int:
    from agent_resume.mcp_server import main as real_main

    real_main()
    return 0


def _serve_main(argv: list[str]) -> int:
    from agent_resume.http_server import main as real_main

    return real_main(argv) if _accepts_argv(real_main) else real_main()


def _eval_main(argv: list[str]) -> int:
    from resume_rag.eval_run import main as real_main

    return real_main(argv) if _accepts_argv(real_main) else real_main()


def _tools_main(argv: list[str]) -> int:
    from agent_resume.cli import main as real_main

    return real_main(argv)


def _run_wizard() -> dict:
    from agent_resume.wizard import run_interactive

    return run_interactive()


def _accepts_argv(fn: Callable[..., Any]) -> bool:
    import inspect

    try:
        return len(inspect.signature(fn).parameters) > 0
    except (TypeError, ValueError):
        return False


def _ensure_corpus(cli_corpus: str | None) -> None:
    """Resolve the corpus for commands that need one; run the wizard inline if nothing resolves."""
    resolved = config.configure(corpus_root=cli_corpus)
    if resolved is None:
        _run_wizard()


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv

    parser = argparse.ArgumentParser(prog="modern-recruiter", description="Local-first resume RAG")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("init", help="First-run setup wizard")

    p = sub.add_parser("ingest", help="Index new/changed resumes")
    p.add_argument("--corpus", default=None)
    p.add_argument("--reset", action="store_true")
    p.add_argument("--folder", action="append", default=[])

    p = sub.add_parser("chat", help="Interactive chat over the corpus")
    p.add_argument("--corpus", default=None)
    p.add_argument("rest", nargs=argparse.REMAINDER)

    p = sub.add_parser("mcp", help="Run the MCP stdio server")
    p.add_argument("--corpus", default=None)

    p = sub.add_parser("serve", help="Run the loopback HTTP server")
    p.add_argument("--corpus", default=None)

    p = sub.add_parser("eval", help="Run the eval suite")
    p.add_argument("--corpus", default=None)

    p = sub.add_parser("tools", help="JSON CLI passthrough (see `tools --help`)")
    p.add_argument("rest", nargs=argparse.REMAINDER)

    args, _unknown = parser.parse_known_args(argv)

    if args.cmd is None:
        parser.print_help()
        return 2

    if args.cmd == "init":
        _run_wizard()
        return 0

    if args.cmd == "tools":
        _ensure_corpus(None)
        return _tools_main(args.rest)

    _ensure_corpus(getattr(args, "corpus", None))

    if args.cmd == "ingest":
        forward = ["--corpus", str(config.require_corpus_root())]
        if args.reset:
            forward.append("--reset")
        for f in args.folder:
            forward.extend(["--folder", f])
        return _ingest_main(forward)

    if args.cmd == "chat":
        return _chat_main(args.rest)

    if args.cmd == "mcp":
        return _mcp_main([])

    if args.cmd == "serve":
        return _serve_main([])

    if args.cmd == "eval":
        return _eval_main([])

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
