"""``nsa serve``: an OpenAI- and Ollama-compatible server, standard library only."""
from __future__ import annotations

import argparse
import hmac
import logging
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from nsa.api.app import handle
from nsa.api.config import MODES, Settings
from nsa.api.engine import Engine

LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1"})
MAX_BODY = 16 * 1024 * 1024


class Handler(BaseHTTPRequestHandler):
    engine: Engine
    api_key: str | None = None
    check_host = True

    def _reply(self, status: int, content_type: str, chunks) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")  # the body ends when the connection does
        self.end_headers()
        for chunk in chunks:
            self.wfile.write(chunk)
            self.wfile.flush()

    def _refuse(self, status: int, message: str) -> None:
        import json
        self._reply(status, "application/json", [json.dumps({"error": {"message": message}}).encode()])

    def _serve(self, method: str) -> None:
        headers = {name.lower(): value for name, value in self.headers.items()}
        host = headers.get("host", "")
        host = host[1:host.find("]")] if host.startswith("[") else host.rsplit(":", 1)[0]
        if self.api_key:
            if not hmac.compare_digest(headers.get("authorization", "").encode(),
                                       f"Bearer {self.api_key}".encode()):
                return self._refuse(401, "invalid API key")
        elif self.check_host and host not in LOOPBACK:
            return self._refuse(403, "unexpected Host header")  # stops DNS rebinding
        body = b""
        if method == "POST":
            # A web page cannot send this type to another origin without permission.
            if headers.get("content-type", "").split(";")[0].strip() != "application/json":
                return self._refuse(415, "Content-Type must be application/json")
            try:
                length = int(headers.get("content-length", ""))
            except ValueError:
                return self._refuse(411, "Content-Length required")
            if not 0 <= length <= MAX_BODY:
                return self._refuse(413, "request body too large")
            body = self.rfile.read(length)
        self._reply(*handle(self.engine, method, self.path, headers, body))

    def do_GET(self) -> None:
        self._serve("GET")

    def do_POST(self) -> None:
        self._serve("POST")

    def log_message(self, format, *args) -> None:
        logging.getLogger("nsa.server").info(format, *args)


def make_server(engine: Engine, host: str = "127.0.0.1", port: int = 11435,
                api_key: str | None = None) -> ThreadingHTTPServer:
    if host not in LOOPBACK and not api_key:
        raise ValueError(f"set an API key (--api-key or NSA_API_KEY) to serve on {host}")
    handler = type("NSAHandler", (Handler,),
                   {"engine": engine, "api_key": api_key, "check_host": host in LOOPBACK})
    return ThreadingHTTPServer((host, port), handler)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="nsa", description="Neural State Architecture")
    commands = root.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="serve an OpenAI- and Ollama-compatible API")
    serve.add_argument("--model", default=os.environ.get("NSA_MODEL"), help="model used for requests to 'nsa'")
    serve.add_argument("--upstream", help="OpenAI-compatible model provider (default: Ollama)")
    serve.add_argument("--upstream-api-key", default=os.environ.get("NSA_UPSTREAM_API_KEY"))
    serve.add_argument("--mode", choices=MODES, default="performance")
    serve.add_argument("--deep-model", help="model used in intelligence mode")
    serve.add_argument("--security", choices=("on", "off"), default="on")
    serve.add_argument("--policy", default="auto", help="'auto' or a JSON/YAML policy file")
    serve.add_argument("--tool-gate", choices=("on", "off"), help="default: on with the auto policy")
    serve.add_argument("--safe-tool", action="append", default=[], help="always callable; repeatable")
    serve.add_argument("--trusted-tool", action="append", default=[], help="output is trusted; repeatable")
    serve.add_argument("--no-review", action="store_true", help="skip intelligence mode's answer check")
    serve.add_argument("--max-context-tokens", type=int)
    serve.add_argument("--data-dir", help="where sessions are kept (default: ~/.nsa)")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=11435)
    serve.add_argument("--api-key", default=os.environ.get("NSA_API_KEY"), help="require this from clients")
    return root


def main(argv: list[str] | None = None) -> None:
    root = parser()
    args = root.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    try:
        settings = Settings(
            upstream=args.upstream, upstream_api_key=args.upstream_api_key, model=args.model,
            deep_model=args.deep_model, mode=args.mode, security=args.security == "on", policy=args.policy,
            tool_gate=None if args.tool_gate is None else args.tool_gate == "on",
            safe_tools=args.safe_tool, trusted_tools=args.trusted_tool,
            review=False if args.no_review else None,
            max_context_tokens=args.max_context_tokens, data_dir=args.data_dir,
        )
        server = make_server(Engine(settings), args.host, args.port, args.api_key)
    except (TypeError, ValueError, OSError) as error:
        root.exit(2, f"nsa: {error}\n")
    print(f"NSA on http://{args.host}:{server.server_port}  (OpenAI: /v1, Ollama: /api)\n"
          f"  model provider {settings.upstream}\n"
          f"  mode {settings.mode}, security {'on, policy ' + str(settings.policy) if settings.security else 'OFF'}",
          file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
