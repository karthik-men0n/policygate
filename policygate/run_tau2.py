"""Entry point that registers ``gated_agent`` before tau2 parses its CLI choices."""

import sys

# tau2's help text contains Greek symbols; Windows redirected stdout defaults to cp1252.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

from policygate import config  # noqa: F401  (loads .env and sets OPENAI_API_KEY)
from tau2.registry import registry

from policygate.tau2_agent import create_gated_agent

if registry.get_agent_factory("gated_agent") is None:
    registry.register_agent_factory(create_gated_agent, "gated_agent")

from tau2.cli import main

if __name__ == "__main__":
    main()
