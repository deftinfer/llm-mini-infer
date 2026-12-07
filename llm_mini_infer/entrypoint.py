"""The container's entrypoint (deploy/Dockerfile; docs/operations.md, "The image").

    docker compose -f deploy/docker-compose.yaml up -d                       # serve: the image's default command
    docker compose -f deploy/docker-compose.yaml run --rm llm-mini-infer hostcheck
        # the host check (llm_mini_infer.hostcheck)
    docker compose -f deploy/docker-compose.yaml run --rm llm-mini-infer python3 -m llm_mini_infer.kernels.build --help
        # any other

**serve** (default) is `llm-mini-infer serve --config $LLM_MINI_INFER_CONFIG <the extra arguments>` (default
`/etc/llm-mini-infer/config.yaml`; the extra arguments are `serve`'s: `--model`, `--set group.key=value`, ...) in this
process, after a line that names the image's build. The launcher checks before it starts anything
(`launcher.prepare`): the model directory is mounted, or a Hugging Face repo id (the model's or its drafter's) downloads
into the cache, and the container's memory holds the pixel arena. A refused start exits 2 with a message that names
the setting to fix (`llm_mini_infer.cli`); an unwritable compile cache only logs a warning. docker's init
(`init: true`) or an orchestrator signals it: SIGTERM drains (`launcher`), and before the drain starts (a download) it
exits at once.
"""

from __future__ import annotations

import logging
import os
import sys

log = logging.getLogger("llm_mini_infer.entrypoint")
CONFIG = "/etc/llm-mini-infer/config.yaml"


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args.pop(0) if args and not args[0].startswith("-") else "serve"
    from .logutil import start_logging

    start_logging("launcher" if cmd == "serve" else "entrypoint")  # serve: this process becomes the launcher
    if cmd == "serve":
        config = os.environ.get("LLM_MINI_INFER_CONFIG", CONFIG)
        log.info("llm-mini-infer %s, configuration %s", os.environ.get("LLM_MINI_INFER_BUILD", "(no build id)"), config)
        from .cli import main as cli

        cli(["serve", "--config", config, *args])
    elif cmd == "hostcheck":
        from .hostcheck import main as hostcheck

        sys.exit(hostcheck(args))
    else:
        os.execvp(cmd, [cmd, *args])


if __name__ == "__main__":
    main()
