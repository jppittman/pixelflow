"""Serve the generated PixelFlow directory on loopback with shared memory enabled."""
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import sys

class Server(ThreadingHTTPServer):
    # Each tab starts eleven module workers together. Concurrent browsers
    # can overflow Python's default listen backlog before accept() catches up.
    request_queue_size = 64

class Handler(SimpleHTTPRequestHandler):
    # Reuse connections for thread.js and its imports across workers.
    protocol_version = "HTTP/1.1"

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

with Server(("127.0.0.1", int(sys.argv[1])), Handler) as server:
    print(f"PixelFlow on http://127.0.0.1:{server.server_port}/ "
          f"({Handler.protocol_version}, backlog {server.request_queue_size})", flush=True)
    server.serve_forever()
