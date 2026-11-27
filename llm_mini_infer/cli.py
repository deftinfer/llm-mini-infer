"""`llm-mini-infer serve --model <dir or repo id> [--runner cuda|fake] [--config x.yaml] [--set group.key=value ...]`;
`llm-mini-infer hostcheck` (llm_mini_infer.hostcheck).

`serve` is also the container's (`llm_mini_infer.entrypoint`). A start it or the launcher refuses (a configuration that
cannot be read or that the schema, the model, the hub or the host refuses: `launcher.prepare`) logs one ERROR line in
every process's format, `ERROR MM-DD HH:MM:SS.mmm [launcher] ...`, and exits 2; argparse's own refusals of a flag keep
its usage line, and exit 2 too.
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Any

from . import config

log = logging.getLogger("llm_mini_infer.cli")


def serve_args(s: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """`serve`'s flags, added to `s`."""
    s.add_argument(
        "--model",
        help="model directory (config.json, tokenizer.json, chat template) or a Hugging Face repo id",
    )
    s.add_argument(
        "--runner",
        choices=["fake", "cuda"],
        help="cuda (the default) or fake (random tokens: tests and benchmarks)",
    )
    s.add_argument(
        "--config",
        help=(
            "path to a YAML configuration file; without it, no file is read "
            "and built-in defaults, CLI flags and --set apply"
        ),
    )
    s.add_argument("--host", help="server bind address (default: 0.0.0.0)")
    s.add_argument("--port", type=int, help="TCP port for the server (default: 8000)")
    s.add_argument(
        "--frontends",
        type=int,
        help=("retired after 0.8.0: one frontend process serves; 1 is still accepted with a warning that names "
              "server.num_frontends, any other value refused"),
    )
    s.add_argument(
        "--served-model-name",
        nargs="+",
        metavar="NAME",
        help=(
            "one or more model names exposed by the API (default: config model.served_model_name); "
            "responses carry the first"
        ),
    )
    s.add_argument(
        "--max-model-len",
        type=int,
        help="maximum context length in tokens (default: model position limit from config.json, else 8192)",
    )
    s.add_argument("--max-num-seqs", type=int, help="maximum concurrent sequences (default: 64)")
    s.add_argument(
        "--max-num-batched-tokens",
        type=int,
        help="maximum batched tokens per scheduler iteration (default: 2048)",
    )
    s.add_argument(
        "--max-num-queued-reqs",
        type=int,
        help=(
            "maximum requests in flight before returning HTTP 503 "
            "(default: unlimited; overrides scheduler.max_num_queued_reqs)"
        ),
    )
    s.add_argument(
        "--max-num-queued-tokens",
        type=int,
        help=(
            "maximum tokens in prompts not yet given a first token before returning HTTP 503 "
            "(default: unlimited; overrides scheduler.max_num_queued_tokens)"
        ),
    )
    s.add_argument("--page-size", type=int, help="KV-cache page size in tokens (default: 16)")
    s.add_argument(
        "--step-ms",
        type=float,
        help="fake runner device time per step in milliseconds (default: 5.0)",
    )
    s.add_argument("--log-level", help="logging level (default: info)")
    s.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="GROUP.KEY=VALUE",
        help=(
            "override any setting, e.g. --set scheduler.policy=priority "
            "(repeatable; takes precedence over individual CLI flags)"
        ),
    )
    return s


def overrides(args: argparse.Namespace) -> dict[str, Any]:
    """The settings that `serve`'s flags give, as `config.load` takes them: the named flags, then every `--set`, which
    wins. Raises ValueError for a malformed `--set`."""
    names = args.served_model_name
    served_name = names[0] if names and len(names) == 1 else names
    flags = {"model.path": args.model, "runner.kind": args.runner, "server.host": args.host,
             "server.port": args.port, "server.num_frontends": args.frontends,
             "model.served_model_name": served_name, "model.max_model_len": args.max_model_len,
             "scheduler.max_num_seqs": args.max_num_seqs, "scheduler.max_num_batched_tokens":
             args.max_num_batched_tokens, "scheduler.max_num_queued_reqs": args.max_num_queued_reqs,
             "scheduler.max_num_queued_tokens": args.max_num_queued_tokens, "dev.cache.page_size": args.page_size,
             "dev.runner.fake.step_ms": args.step_ms, "observability.log_level": args.log_level}
    out = {k: v for k, v in flags.items() if v is not None}
    out.update(config.parse_override(o) for o in args.set)
    return out


def refused_from(path: str | None, given: dict[str, Any], keys: tuple[str, ...]) -> str:
    """Where the settings `config.load` refused (`config.Refused.keys`) came from, for its ERROR line: the file (or
    nothing, without one) when the command line gave none; the command line and the key when it gave one of them, or a
    group of one or a key inside one (its value wins over the file's); else the file and the command line."""
    if not given:
        return f" {path}" if path else ""
    key = next((k for k in given if any(k == r or k.startswith(r + ".") or r.startswith(k + ".") for r in keys)),
               None)
    if key is not None:
        return f" from the command line ({key})"
    return f" {path} and the command line" if path else " from the command line"


def serve_config(argv: list[str], config_path: str | None = None) -> config.Config:
    """The configuration that `llm-mini-infer serve <argv>` loads, `config_path` its file unless `argv` names one with
    `--config` (the container's: `LLM_MINI_INFER_CONFIG`); flags `serve` does not know are left out. Raises OSError
    or ValueError; a malformed flag exits through argparse with status 2. The image's checks and the tests build
    their configuration with it, then check it with `launcher.prepare`."""
    args, _ = serve_args(argparse.ArgumentParser(add_help=False)).parse_known_args(argv)
    return config.load(args.config or config_path, overrides(args))


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else list(argv)
    if args[:1] == ["hostcheck"]:  # its own flags
        from .hostcheck import main as hostcheck

        sys.exit(hostcheck(args[1:]))
    parser = argparse.ArgumentParser(prog="llm-mini-infer")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("hostcheck", help="check this machine (the GPU and host, host speed, startup and a load) against "
                                     "reference numbers (llm-mini-infer hostcheck --help)")
    serve_args(sub.add_parser("serve", help="run the OpenAI-compatible server"))
    args = parser.parse_args(args)
    from .logutil import start_logging

    start_logging("launcher")  # before the load: a retired setting's warning (`config.RETIRED_OPERATOR`)
    try:
        given = overrides(args)
    except ValueError as exc:  # a malformed --set
        log.error("configuration from the command line: %s", exc)
        sys.exit(2)
    try:
        cfg = config.load(args.config, given)
    except config.Refused as exc:  # a setting refused
        log.error("configuration%s: %s", refused_from(args.config, given, exc.keys), exc)
        sys.exit(2)
    except (OSError, ValueError) as exc:  # a missing or unreadable file, or one that is not a YAML mapping
        log.error("configuration%s: %s", f" {args.config}" if args.config else "", exc)
        sys.exit(2)
    if not cfg.model.path:
        log.error("configuration: --model (or model.path in the configuration file) is required")
        sys.exit(2)
    from .launcher import serve

    sys.exit(serve(cfg))


if __name__ == "__main__":
    main()
