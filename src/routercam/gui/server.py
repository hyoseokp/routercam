"""Local web server of the graphical interface: the pages of static/ and a JSON interface to gui.model.Project.

It listens on 127.0.0.1 only and answers only requests addressed to this machine that do not come from a page of another
site.  POST /api/NAME with a JSON body calls the function of that name below, and GET /api/NAME?key=value does so for
the requests that change nothing (READS); an error of the model comes back as {"error": message} with status 400.
"""
from __future__ import annotations

import atexit
import json
import math
import mimetypes
import os
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .model import Project

STATIC = Path(__file__).with_name("static")


def clean(x):
    """Numbers that JSON cannot hold (nan, inf) become null."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x


def xy(q):
    return float(q.get("x", 0.0)), float(q.get("y", 0.0))


def num(q, key, kind=float):
    return kind(q[key]) if q.get(key) not in (None, "") else None


def api_job(p, q):
    job = p.jobs[q["id"]]
    return dict(progress=job.progress, done=job.done, error=job.error, result=job.result)


def api_solve(p, q):
    orders, ds = num(q, "orders", int), num(q, "ds")              # None: those of the settings
    if (orders is not None and orders < 1) or (ds is not None and ds <= 0):
        raise ValueError("give orders from 1 and a pupil grid above 0")
    return dict(id=p.start_solve(x=float(q["x"]), y=float(q["y"]), orders=orders, ds=ds,
                                 photodiode=q.get("photodiode") or None, device=q.get("device", "router"),
                                 compute=q.get("compute") or "cpu"))


def api_cancel(p, q):
    p.jobs[q["id"]].cancel = True
    return {}


def api_open(p, q):
    layers = q.get("layers")
    if isinstance(layers, str) and layers:
        from ..cli import _layers
        layers = _layers(layers)
    p.open(q["path"], layers or None)
    return p.state()


def api_optics(p, q):
    p.set_optics(q.get("lens") or None, num(q, "half"))
    return p.state()


def api_focus(p, q):
    p.set_focus(num(q, "distance"))
    return p.state()


def api_pixel(p, q):
    p.set_pixel(q.get("fields", {}), bool(q.get("cfa")), q.get("photodiode"))
    return p.state()


def api_start(p, q):
    p.start_run(q["out"], q.get("config", {}), q.get("init", 0.5), q.get("device", "cpu"), bool(q.get("synthetic")),
                int(q.get("threads", 1)), bool(q.get("on_filters")))
    return p.state()


def api_stop(p, q):
    p.stop_run()
    return p.run_state()


ROUTES = {
    "state": lambda p, q: p.state(),
    "lens": lambda p, q: p.lens_geometry(),
    "rays": lambda p, q: p.rays(*xy(q), float(q.get("wl", 540.0))),
    "field": lambda p, q: p.field(*xy(q), num(q, "ds")),
    "stack": lambda p, q: p.stack(*xy(q), q.get("device", "router")),
    "patterns": lambda p, q: p.patterns(),
    "solve": api_solve,
    "job": api_job,
    "cancel": api_cancel,
    "map": lambda p, q: p.intensity(q["id"], int(q["j"]), int(q.get("n", -1))),
    "run": lambda p, q: p.run_state(int(q.get("since", 0))),
    "open": api_open,
    "optics": api_optics,
    "focus": api_focus,
    "pixel": api_pixel,
    "start": api_start,
    "stop": api_stop,
}
READS = {"state", "lens", "rays", "field", "stack", "patterns", "job", "map", "run"}


class Handler(BaseHTTPRequestHandler):
    project: Project = None

    def log_message(self, *args):
        pass

    def reply(self, code, body, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        """The request names this machine as its host and, if it carries an Origin, comes from a page of this server."""
        host = self.headers.get("Host") or ""
        ok = host.rsplit(":", 1)[0] in ("127.0.0.1", "localhost") and self.headers.get("Origin") in (None, f"http://{host}")
        if not ok:
            self.reply(403, b'{"error": "request from another site"}')
        return ok

    def call(self, name, q):
        if name not in ROUTES:
            return self.reply(404, b'{"error": "unknown request"}')
        try:
            body = json.dumps(clean(ROUTES[name](self.project, q))).encode()
        except Exception as ex:
            text = str(ex) if isinstance(ex, (ValueError, RuntimeError)) else f"{type(ex).__name__}: {ex}"
            return self.reply(400, json.dumps(dict(error=text[:400])).encode())
        self.reply(200, body)

    def do_GET(self):
        if not self.local():
            return
        u = urlparse(self.path)
        if u.path.startswith("/api/"):
            if u.path[5:] in ROUTES.keys() - READS:
                return self.reply(405, b'{"error": "this request takes POST"}')
            return self.call(u.path[5:], {k: v[0] for k, v in parse_qs(u.query).items()})
        name = u.path.lstrip("/") or "index.html"
        f = STATIC / name
        if "/" in name or "\\" in name or f.parent != STATIC or not f.is_file():
            return self.reply(404, b"not found", "text/plain")
        ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
        self.reply(200, f.read_bytes(), "text/javascript" if name.endswith(".js") else ctype)

    def do_POST(self):
        if not self.local():
            return
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        try:
            q = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return self.reply(400, b'{"error": "the body is not JSON"}')
        self.call(u.path[5:] if u.path.startswith("/api/") else "", q)


class Server(ThreadingHTTPServer):
    """The HTTP server, with SO_REUSEADDR only where it means a quick restart: on Windows it lets a second server listen
    on a port that is in use."""
    allow_reuse_address = os.name != "nt"


def make_server(project, port=8765):
    """HTTP server of the interface for the project on 127.0.0.1 (port 0: any free port)."""
    return Server(("127.0.0.1", port), type("ProjectHandler", (Handler,), dict(project=project)))


def serve(project, port=8765, browser=True):
    """Serve the interface for the project on http://127.0.0.1:port until interrupted.  A design run started from the
    interface is stopped with it."""
    httpd = make_server(project, port)
    atexit.register(project.stop_run)
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    print(f"routercam gui: {url}  (Ctrl+C stops it and a design run started from the page)", flush=True)
    if browser:
        threading.Timer(0.5, webbrowser.open, (url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        project.stop_run()
