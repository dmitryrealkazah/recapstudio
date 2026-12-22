"""Подставной процесс b13604. Управление только через окружение теста."""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

mode = os.environ["FAKE_MODE"]
directory = Path(os.environ["FAKE_DIR"])
alias = sys.argv[sys.argv.index("--alias") + 1]


def crash() -> None:
    print(
        "ggml_backend_cuda_buffer_type_alloc_buffer: cudaMalloc failed: out of memory",
        file=sys.stderr,
        flush=True,
    )
    os._exit(2)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    verified = False

    def reply(self, body: object, status: int = 200) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/health":
            if mode == "loading":
                (directory / "waiting").touch()
                time.sleep(60)
            if mode == "ok" and not (directory / "loading").exists():
                (directory / "loading").touch()
                self.reply({"error": "loading"}, 503)
                return
            self.reply({"status": "ok"})
        elif self.path == "/v1/models":
            self.verified = True
            if mode == "close_alias":
                self.close_connection = True
            self.reply({"data": [{"id": alias}]})
        elif self.path == "/props":
            self.reply(
                {
                    "build_info": "other" if mode == "version" else "b13604-eab7ba7ff",
                    "total_slots": 1,
                    "default_generation_settings": {
                        "n_ctx": 512 if mode == "ctx" else 4096
                    },
                    "modalities": {"vision": True},
                }
            )
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        assert self.path == "/v1/chat/completions"
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        repeated = (directory / "posts").exists()
        with (directory / "posts").open("a") as stream:
            print(json.dumps(body), file=stream)
        assert self.verified
        print(body, flush=True)
        if mode == "log_oom":
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            print(
                "0.04.307.123 E ggml_backend_cuda_buffer_type_alloc_buffer: "
                "allocating 256.00 MiB on device 0: cudaMalloc failed: out of memory",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(60)
        if mode == "blocked":
            (directory / "waiting").touch()
            time.sleep(60)
        if mode == "crash":
            crash()
        if mode == "overflow":
            self.reply({"error": {"type": "exceed_context_size_error"}}, 400)
        elif mode == "oom":
            self.reply({"error": {"message": "CUDA out of memory"}}, 500)
        elif mode == "bad" or (mode == "echo" and repeated):
            self.reply({"error": body}, 500)
        elif mode == "invalid":
            self.reply(["private"])
        elif mode == "redirect":
            self.send_response(307)
            self.send_header("Location", "https://example.invalid/")
            self.send_header("Content-Length", "0")
            self.end_headers()
        else:
            self.reply({"pid": os.getpid()})


if __name__ == "__main__":
    assert not any(k.upper().startswith("LLAMA_ARG_") for k in os.environ)
    if mode == "startup_oom":
        crash()
    if mode == "no_cuda":
        sys.exit(1)
    print(
        "offloaded 36/37 layers to GPU"
        if mode == "partial"
        else "offloaded 37/37 layers to GPU"
    )
    print(
        "mtmd_backends: using CPU backend"
        if mode == "cpu"
        else "mtmd_backends: using CUDA0 backend"
    )
    if mode != "no_kv":
        print("llama_kv_cache: CUDA0 KV buffer size = 576.00 MiB")
    if mode == "foreign":
        print(f"listening on http://127.0.0.1:{os.environ['FOREIGN_PORT']}", flush=True)
        time.sleep(60)
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        print(f"listening on http://localhost:{server.server_port}", flush=True)
        if mode == "release":
            while not (directory / "posts").exists():
                server.handle_request()
        else:
            server.serve_forever()
    (directory / "released").touch()
    time.sleep(60)
