"""Claude Code (`claude -p`) as the resolver and the summaries use it: where the command is and with which environment
it starts. Ported from archivio-core (archivio/claude_cli.py).

The calls go through the subscription (the Claude Code seat), not the API: Claude Code must have logged in once
(`claude login`), or the long-lived token of `claude setup-token` is in INDEXER_CLAUDE_OAUTH_TOKEN.

Added here: on Windows an npm install puts a `claude.cmd` shim in the PATH. Started through it, every argument passes
through cmd.exe, which mangles the quotes of the JSON schema the resolver sends; the shim only runs the real
`claude.exe` that sits in the package, so that is the one started.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from .settings import get_settings

# variables a Claude Code session / desktop app passes to its child processes: a process started from there would
# hand them to `claude -p`, which would then behave as part of that session (the host's auth, its session id).
HOST_SESSION_VARS = ("CLAUDECODE", "CLAUDE_PID", "CLAUDE_EFFORT", "CLAUDE_AGENT_SDK_VERSION",
                     "CLAUDE_PREVIEW_CLASSIFIER_FLOOR")


def _real_exe(path: str) -> str:
    """For an npm shim (`claude.cmd`, or the extension-less sh script beside it), the executable it runs."""
    p = Path(path)
    if p.suffix.lower() in (".cmd", ".bat", ".ps1", "") and os.name == "nt":
        exe = p.parent / "node_modules" / "@anthropic-ai" / "claude-code" / "bin" / "claude.exe"
        if exe.exists():
            return str(exe)
    return path


def find_claude_cli() -> str | None:
    """The `claude` command: INDEXER_CLAUDE_CLI, otherwise the one in the PATH, otherwise the native installer's."""
    s = get_settings()
    if s.claude_cli:
        return _real_exe(s.claude_cli)
    found = shutil.which("claude") or shutil.which("claude.exe")
    if found:
        return _real_exe(found)
    for cand in (Path.home() / ".local" / "bin" / "claude.exe", Path.home() / ".local" / "bin" / "claude",
                 Path.home() / ".claude" / "local" / "claude"):
        if cand.exists():
            return str(cand)
    return None


def claude_env() -> dict[str, str]:
    """Environment for `claude -p`: without the variables of a Claude Code session the process may have been started
    from and, when set, with the long-lived token (INDEXER_CLAUDE_OAUTH_TOKEN)."""
    env = {k: v for k, v in os.environ.items()
           if k not in HOST_SESSION_VARS and not (k.startswith("CLAUDE_CODE_") and k != "CLAUDE_CODE_OAUTH_TOKEN")}
    token = get_settings().claude_oauth_token.strip()
    if token:
        env["CLAUDE_CODE_OAUTH_TOKEN"] = token
    return env
