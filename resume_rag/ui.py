"""Professional terminal UI for Resume RAG (Rich). Falls back to plain print if unavailable."""

from __future__ import annotations

import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

# Optional Rich
try:
    from rich.console import Console, Group
    from rich.live import Live
    from rich.markdown import Markdown
    from rich.panel import Panel
    from rich.progress import (
        BarColumn,
        MofNCompleteColumn,
        Progress,
        SpinnerColumn,
        TaskProgressColumn,
        TextColumn,
        TimeElapsedColumn,
    )
    from rich.rule import Rule
    from rich.status import Status
    from rich.table import Table
    from rich.text import Text
    from rich.theme import Theme

    _THEME = Theme(
        {
            "brand": "bold cyan",
            "ok": "bold green",
            "warn": "bold yellow",
            "err": "bold red",
            "muted": "dim",
            "label": "bold white",
            "user": "bold bright_blue",
            "assistant": "bold bright_magenta",
            "source": "cyan",
            "meta": "dim italic",
        }
    )
    console = Console(theme=_THEME, highlight=False)
    HAS_RICH = True
except ImportError:
    HAS_RICH = False
    console = None  # type: ignore


def force_utf8_stdio() -> None:
    """Make stdout/stderr UTF-8 tolerant.

    Windows consoles default to cp1252. Resume text and model output are full of
    em dashes, curly quotes and ellipses, which raise UnicodeEncodeError on the
    plain-print path and kill the session mid-answer.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


def is_tty() -> bool:
    try:
        return sys.stdout.isatty()
    except Exception:
        return False


def plain_print(*args: Any, **kwargs: Any) -> None:
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)


@dataclass
class ServiceStatus:
    name: str
    state: str  # ok | warn | err | skip
    detail: str = ""


@dataclass
class PipelineTimers:
    retrieve_s: float = 0.0
    rerank_s: float = 0.0
    llm_s: float = 0.0
    total_s: float = 0.0
    model: str = ""
    mode: str = ""
    role: str = "ALL"
    sources_n: int = 0
    phase: str = ""


def banner() -> None:
    if not HAS_RICH or not is_tty():
        plain_print("=" * 56)
        plain_print("  Modern Recruiter")
        plain_print("  Recruiting copilot · hybrid search · citations")
        plain_print("=" * 56)
        return
    title = Text()
    title.append("Modern Recruiter", style="brand")
    subtitle = Text(
        "Hybrid search  ·  free remote LLMs  ·  local embeds  ·  citations always",
        style="muted",
    )
    console.print(
        Panel(
            Group(title, subtitle),
            border_style="cyan",
            padding=(0, 2),
        )
    )


def _dot(state: str) -> str:
    return {"ok": "[ok]●[/ok]", "warn": "[warn]●[/warn]", "err": "[err]●[/err]", "skip": "[muted]○[/muted]"}.get(
        state, "[muted]○[/muted]"
    )


def services_panel(services: list[ServiceStatus], corpus: dict[str, Any] | None = None) -> None:
    corpus = corpus or {}
    if not HAS_RICH or not is_tty():
        plain_print("\nServices:")
        for s in services:
            plain_print(f"  [{s.state:4}] {s.name:16} {s.detail}")
        if corpus:
            plain_print(
                f"Corpus: chunks={corpus.get('chunks')} people={corpus.get('people')} "
                f"email={corpus.get('with_email')} suppress={corpus.get('suppress')}"
            )
        return

    table = Table(show_header=True, header_style="label", box=None, pad_edge=False, expand=True)
    table.add_column("Service", style="white", min_width=16)
    table.add_column("", width=2)
    table.add_column("Status", min_width=8)
    table.add_column("Detail", style="muted")

    state_label = {"ok": "ready", "warn": "degraded", "err": "down", "skip": "n/a"}
    for s in services:
        table.add_row(s.name, _dot(s.state), state_label.get(s.state, s.state), s.detail or "")

    body: list[Any] = [table]
    if corpus:
        meta = Table(show_header=False, box=None, pad_edge=False)
        meta.add_column(style="muted")
        meta.add_column(style="white")
        meta.add_row("Chunks", str(corpus.get("chunks", "—")))
        meta.add_row("BM25 docs", str(corpus.get("bm25", "—")))
        meta.add_row("People", str(corpus.get("people", "—")))
        meta.add_row("With email", str(corpus.get("with_email", "—")))
        meta.add_row("Suppress", str(corpus.get("suppress", "—")))
        meta.add_row("Last ingest", str(corpus.get("last_ingest", "—")))
        meta.add_row("Folders", str(corpus.get("folders", "—")))
        body.append(Rule(style="dim"))
        body.append(Text("Corpus", style="label"))
        body.append(meta)

    console.print(
        Panel(
            Group(*body),
            title="[label]System status[/label]",
            border_style="blue",
            padding=(0, 1),
        )
    )


def session_bar(mode: str, role: str | None) -> None:
    role_s = role or "ALL"
    if not HAS_RICH or not is_tty():
        plain_print(f"mode={mode}  role={role_s}  |  /help  /status  /exit\n")
        return
    t = Text()
    t.append(" mode ", style="muted")
    t.append(mode, style="bold bright_cyan")
    t.append("   role ", style="muted")
    t.append(role_s, style="bold bright_green")
    t.append("   ", style="muted")
    t.append("/help  /status  /mode  /role  /exit", style="muted")
    console.print(Panel(t, border_style="dim", padding=(0, 1)))


def print_help(text: str) -> None:
    if not HAS_RICH or not is_tty():
        plain_print(text)
        return
    console.print(
        Panel(
            Markdown(text if text.strip().startswith("#") else f"```\n{text}\n```"),
            title="[label]Help[/label]",
            border_style="dim",
        )
    )


def print_user_question(question: str, mode: str, role: str | None) -> None:
    if not HAS_RICH or not is_tty():
        plain_print(f"\n>>> YOU [{mode}] {question}\n")
        return
    head = Text()
    head.append("YOU", style="user")
    head.append(f"  ·  {mode}", style="muted")
    if role:
        head.append(f"  ·  {role}", style="muted")
    console.print()
    console.print(
        Panel(
            Text(question, style="white"),
            title=head,
            border_style="bright_blue",
            padding=(0, 1),
        )
    )


def print_assistant_answer(
    answer: str,
    *,
    model: str,
    mode: str,
    citations: list[str] | None = None,
    warnings: list[str] | None = None,
    timers: PipelineTimers | None = None,
) -> None:
    if not HAS_RICH or not is_tty():
        plain_print(f"\n<<< ASSISTANT [{model} | {mode}]\n")
        plain_print(answer)
        if warnings:
            for w in warnings:
                plain_print("WARN:", w)
        if citations:
            plain_print("\nSources:")
            for c in citations:
                plain_print(" •", c)
        if timers:
            plain_print(
                f"\n-- retrieve {timers.retrieve_s:.1f}s · llm {timers.llm_s:.1f}s · "
                f"total {timers.total_s:.1f}s · {timers.model} --\n"
            )
        return

    head = Text()
    head.append("ASSISTANT", style="assistant")
    head.append(f"  ·  {mode}", style="muted")
    head.append(f"  ·  {model}", style="meta")

    # Prefer markdown rendering for structured shortlists
    try:
        body: Any = Markdown(answer)
    except Exception:
        body = Text(answer)

    console.print(
        Panel(
            body,
            title=head,
            border_style="bright_magenta",
            padding=(1, 2),
        )
    )

    if warnings:
        for w in warnings:
            console.print(f"[warn]⚠ {w}[/warn]")

    if citations:
        src_table = Table(show_header=True, header_style="label", box=None, padding=(0, 1))
        src_table.add_column("#", style="muted", width=3)
        src_table.add_column("Citation", style="source")
        for i, c in enumerate(citations, 1):
            style = "warn" if "SUPPRESSED" in c else "source"
            src_table.add_row(str(i), Text(c, style=style))
        console.print(
            Panel(src_table, title="[label]Sources[/label]", border_style="cyan", padding=(0, 1))
        )

    if timers:
        footer = Text(style="meta")
        footer.append("⏱ ")
        footer.append(f"retrieve {timers.retrieve_s:.1f}s")
        if timers.rerank_s:
            footer.append(f"  ·  rerank {timers.rerank_s:.1f}s")
        footer.append(f"  ·  llm {timers.llm_s:.1f}s")
        footer.append(f"  ·  total {timers.total_s:.1f}s")
        footer.append(f"  ·  {timers.sources_n} sources")
        footer.append(f"  ·  role={timers.role}")
        console.print(footer)
    console.print()


def print_system(msg: str, style: str = "muted") -> None:
    if not HAS_RICH or not is_tty():
        plain_print(msg)
        return
    console.print(Text(msg, style=style))


def print_error(msg: str) -> None:
    if not HAS_RICH or not is_tty():
        plain_print("ERROR:", msg)
        return
    console.print(Panel(Text(msg, style="err"), title="[err]Error[/err]", border_style="red"))


def print_ok(msg: str) -> None:
    if not HAS_RICH or not is_tty():
        plain_print(msg)
        return
    console.print(f"[ok]✓[/ok] {msg}")


def print_info_panel(title: str, body: str, border: str = "blue") -> None:
    if not HAS_RICH or not is_tty():
        plain_print(f"\n--- {title} ---")
        plain_print(body)
        plain_print("---------------\n")
        return
    console.print(
        Panel(
            Text(body) if not body.strip().startswith("#") else Markdown(body),
            title=f"[label]{title}[/label]",
            border_style=border,
            padding=(0, 1),
        )
    )


def print_coverage(text: str) -> None:
    print_info_panel("Coverage", text, border="green")


def print_contacts(text: str) -> None:
    print_info_panel("Contacts", text, border="blue")


@contextmanager
def phase_status(message: str) -> Iterator[None]:
    """Spinner while a phase runs (TTY + Rich only)."""
    if not HAS_RICH or not is_tty():
        plain_print(f"  … {message}")
        yield
        return
    with console.status(f"[brand]{message}[/brand]", spinner="dots"):
        yield


@contextmanager
def multi_phase() -> Iterator[dict[str, Any]]:
    """
    Yields a small controller: ctl['set']("message") updates spinner text.
    """
    state: dict[str, Any] = {"msg": "Working…"}

    if not HAS_RICH or not is_tty():
        def set_msg(m: str) -> None:
            state["msg"] = m
            plain_print(f"  … {m}")

        state["set"] = set_msg
        yield state
        return

    with Status("[brand]Working…[/brand]", console=console, spinner="dots") as status:
        def set_msg(m: str) -> None:
            state["msg"] = m
            status.update(f"[brand]{m}[/brand]")

        state["set"] = set_msg
        yield state


def prompt_text(mode: str, role: str | None) -> str:
    role_s = (role or "ALL")[:20]
    return f"resume-rag ({mode}|{role_s})> "


# --- input with history + completion (prompt_toolkit when available) --------

_PT: dict[str, Any] = {"session": None, "tried": False}

COMMANDS = [
    "/help", "/status", "/roles", "/role ", "/mode ", "/contacts ", "/coverage",
    "/reindex", "/eval", "/export ", "/why ", "/decide ", "/note ", "/history ",
    "/mandate ", "/mandates", "/clear", "/exit",
]
MODE_WORDS = ["search", "candid", "shortlist", "contact", "compare", "coverage"]


def _get_pt_session(completions: list[str] | None = None):
    """Lazily build a prompt_toolkit session: history, arrows, tab-complete."""
    if _PT["session"] is not None or _PT["tried"]:
        return _PT["session"]
    _PT["tried"] = True
    if not is_tty():
        return None
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.completion import WordCompleter
        from prompt_toolkit.history import FileHistory

        from . import config

        config.RAG_HOME.mkdir(parents=True, exist_ok=True)
        words = list(COMMANDS) + MODE_WORDS + list(completions or [])
        _PT["session"] = PromptSession(
            history=FileHistory(str(config.RAG_HOME / "chat_history.txt")),
            completer=WordCompleter(words, ignore_case=True, sentence=True),
            complete_while_typing=False,
        )
    except Exception:
        _PT["session"] = None
    return _PT["session"]


def set_completions(names: list[str]) -> None:
    """Feed candidate names into tab-completion after the person store loads."""
    _PT["session"] = None
    _PT["tried"] = False
    _get_pt_session(names)


def read_line(mode: str, role: str | None) -> str:
    """Read user input with history, arrow keys and tab-completion when possible."""
    session = _get_pt_session()
    if session is not None:
        try:
            from prompt_toolkit.formatted_text import HTML

            role_s = (role or "ALL")[:24]
            return session.prompt(
                HTML(
                    f"\n<ansicyan>resume-rag</ansicyan> "
                    f"<ansiblue>{mode}</ansiblue>·<ansigreen>{role_s}</ansigreen> "
                    f"<ansiwhite>></ansiwhite> "
                )
            ).strip()
        except (EOFError, KeyboardInterrupt):
            raise
        except Exception:
            pass
    if HAS_RICH and is_tty():
        console.print()
        console.print(
            Text.assemble(
                ("╭─ ", "dim"),
                ("resume-rag", "brand"),
                (" · ", "dim"),
                (mode, "bright_cyan"),
                (" · ", "dim"),
                (role or "ALL", "bright_green"),
            )
        )
        return console.input("[brand]╰─▶ [/brand]").strip()
    return input(prompt_text(mode, role)).strip()


# --- streaming answer rendering -------------------------------------------


class StreamRenderer:
    """Render tokens as they arrive; fall back to plain incremental printing."""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.buf: list[str] = []
        self._live = None

    def __enter__(self) -> "StreamRenderer":
        if HAS_RICH and is_tty():
            header = Text()
            header.append("ASSISTANT", style="assistant")
            header.append(f"  ·  {self.mode}", style="muted")
            header.append("  ·  streaming", style="meta")
            self._live = Live(
                Panel(Text(""), title=header, border_style="bright_magenta", padding=(1, 2)),
                console=console,
                refresh_per_second=12,
                transient=True,
            )
            self._live.__enter__()
        else:
            plain_print(f"\n<<< ASSISTANT [{self.mode}] (streaming)\n")
        return self

    def feed(self, piece: str) -> None:
        self.buf.append(piece)
        if self._live is not None:
            body = "".join(self.buf)
            # Tail the text so a long answer keeps the newest content on screen.
            lines = body.splitlines()
            view = "\n".join(lines[-30:]) if len(lines) > 30 else body
            header = Text()
            header.append("ASSISTANT", style="assistant")
            header.append(f"  ·  {self.mode}", style="muted")
            header.append("  ·  streaming", style="meta")
            self._live.update(
                Panel(Text(view), title=header, border_style="bright_magenta", padding=(1, 2))
            )
        else:
            sys.stdout.write(piece)
            sys.stdout.flush()

    @property
    def text(self) -> str:
        return "".join(self.buf)

    def __exit__(self, *exc: Any) -> None:
        if self._live is not None:
            self._live.__exit__(*exc)
            self._live = None
        elif not HAS_RICH or not is_tty():
            plain_print("")


def check_remote_services() -> list[ServiceStatus]:
    """Lightweight connectivity checks (key present + optional HTTP ping)."""
    import requests

    from . import config

    out: list[ServiceStatus] = []

    # OpenRouter
    if not config.OPENROUTER_API_KEY:
        out.append(ServiceStatus("OpenRouter", "err", "no API key in .env"))
    else:
        try:
            r = requests.get(
                f"{config.OPENROUTER_BASE}/models",
                headers={"Authorization": f"Bearer {config.OPENROUTER_API_KEY}"},
                timeout=12,
            )
            if r.status_code == 200:
                out.append(ServiceStatus("OpenRouter", "ok", "API reachable · free models"))
            elif r.status_code == 401:
                out.append(ServiceStatus("OpenRouter", "err", "unauthorized key"))
            elif r.status_code == 429:
                out.append(ServiceStatus("OpenRouter", "warn", "rate limited (will failover)"))
            else:
                out.append(ServiceStatus("OpenRouter", "warn", f"HTTP {r.status_code}"))
        except Exception as exc:
            out.append(ServiceStatus("OpenRouter", "warn", f"unreachable ({type(exc).__name__})"))

    # Gemini
    if not config.GOOGLE_API_KEY:
        out.append(ServiceStatus("Gemini", "err", "no GOOGLE_API_KEY in .env"))
    else:
        try:
            r = requests.get(
                f"{config.GEMINI_API_BASE}/models",
                params={"key": config.GOOGLE_API_KEY},
                timeout=12,
            )
            if r.status_code == 200:
                out.append(ServiceStatus("Gemini", "ok", "API reachable · free tier"))
            elif r.status_code in (401, 403):
                out.append(ServiceStatus("Gemini", "err", "key rejected"))
            elif r.status_code == 429:
                out.append(ServiceStatus("Gemini", "warn", "rate limited"))
            else:
                out.append(ServiceStatus("Gemini", "warn", f"HTTP {r.status_code}"))
        except Exception as exc:
            out.append(ServiceStatus("Gemini", "warn", f"unreachable ({type(exc).__name__})"))

    # Ollama Cloud
    if not config.OLLAMA_API_KEY:
        out.append(ServiceStatus("Ollama Cloud", "warn", "no key · chat failover limited"))
    else:
        try:
            r = requests.get(
                f"{config.OLLAMA_CLOUD_BASE}/api/tags",
                headers={"Authorization": f"Bearer {config.OLLAMA_API_KEY}"},
                timeout=12,
            )
            if r.status_code == 200:
                n = len((r.json() or {}).get("models") or [])
                out.append(ServiceStatus("Ollama Cloud", "ok", f"API reachable · {n} models"))
            elif r.status_code == 401:
                out.append(ServiceStatus("Ollama Cloud", "err", "unauthorized key"))
            else:
                out.append(ServiceStatus("Ollama Cloud", "warn", f"HTTP {r.status_code}"))
        except Exception as exc:
            out.append(ServiceStatus("Ollama Cloud", "warn", f"unreachable ({type(exc).__name__})"))

    return out


def make_ingest_progress():
    """Rich Progress for ingest, or None."""
    if not HAS_RICH or not is_tty():
        return None
    return Progress(
        SpinnerColumn(),
        TextColumn("[brand]{task.description}[/brand]"),
        BarColumn(bar_width=28),
        TaskProgressColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
        transient=False,
    )


def goodbye() -> None:
    if not HAS_RICH or not is_tty():
        plain_print("bye")
        return
    console.print("[muted]Session ended. Good hunting.[/muted]")
