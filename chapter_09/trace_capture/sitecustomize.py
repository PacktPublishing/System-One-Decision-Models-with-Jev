"""Capture Jev HTTP attempts in benchmark subprocesses with CH12_WIRE_LOG set."""
import json
import os
import threading
import time
import uuid


def enable_capture(destination):
    import fcntl
    import httpx2
    from langsmith.run_helpers import get_current_run_tree

    send_request = httpx2.HTTPTransport.handle_request
    writer_lock = threading.Lock()

    def write_event(event):
        with writer_lock, open(destination, "a", encoding="utf-8") as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            stream.write(json.dumps(event, separators=(",", ":")) + "\n")
            stream.flush()

    def capture(transport, request):
        if request.method != "POST" or request.url.path != "/v1/systemone":
            return send_request(transport, request)

        body = request.content
        if request.headers.get("content-encoding") == "zstd":
            try:
                from compression.zstd import decompress
            except ImportError:
                from backports.zstd import decompress
            body = decompress(body)
        span = get_current_run_tree()
        request_id = uuid.uuid4().hex
        write_event({
            "event": "request", "id": request_id, "at_ns": time.time_ns(),
            "method": request.method, "path": request.url.path, "body": json.loads(body),
            "item": (span.inputs or {}).get("item") if span else None,
            "span": str(span.id) if span else None, "trace": str(span.trace_id) if span else None,
        })
        try:
            response = send_request(transport, request)
        except Exception as error:
            write_event({"event": "error", "id": request_id, "at_ns": time.time_ns(),
                         "error": type(error).__name__})
            raise
        write_event({"event": "response_headers", "id": request_id, "at_ns": time.time_ns(),
                     "status": response.status_code})
        return response

    httpx2.HTTPTransport.handle_request = capture


if os.environ.get("CH12_WIRE_LOG"):
    # Claude may also launch a system Python without the chapter's SDK installed.
    import importlib.util

    if importlib.util.find_spec("httpx2") and importlib.util.find_spec("langsmith"):
        enable_capture(os.environ["CH12_WIRE_LOG"])
