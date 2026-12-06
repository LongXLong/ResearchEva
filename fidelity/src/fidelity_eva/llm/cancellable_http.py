"""Per-request connection cancellation, including the wait for HTTP headers."""

from __future__ import annotations

import http.client
import socket
import threading
import urllib.request


class RequestCancelled(Exception):
    pass


class Cancellation:
    def __init__(self):
        self.event = threading.Event()
        self._lock = threading.Lock()
        self._connections = []
        self._sockets = []

    def check(self):
        if self.event.is_set():
            raise RequestCancelled("another attempt completed or the request deadline expired")

    @staticmethod
    def _close_socket(sock):
        if sock is None:
            return
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            sock.close()
        except OSError:
            pass

    def register_connection(self, connection):
        with self._lock:
            self._connections.append(connection)
        self.check()

    def register_socket(self, sock):
        if sock is not None:
            with self._lock:
                self._sockets.append(sock)
                cancelled = self.event.is_set()
            if cancelled:
                self._close_socket(sock)
        self.check()

    def cancel(self):
        self.event.set()
        with self._lock:
            sockets = [*self._sockets, *(getattr(c, "sock", None) for c in self._connections)]
        for sock in sockets:
            self._close_socket(sock)


def urlopen(request, timeout):
    cancellation = getattr(request, "_fidelity_cancellation", None)
    if cancellation is None:
        return urllib.request.urlopen(request, timeout=timeout)

    class CancellableConnection:
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            cancellation.register_connection(self)

        def connect(self):
            cancellation.check()
            super().connect()
            cancellation.register_socket(self.sock)

        def getresponse(self):
            response = super().getresponse()
            sock = getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
            try:
                cancellation.register_socket(sock)
            except RequestCancelled:
                response.close()
                raise
            return response

    class HTTPConnection(CancellableConnection, http.client.HTTPConnection):
        pass

    class HTTPSConnection(CancellableConnection, http.client.HTTPSConnection):
        pass

    class HTTPHandler(urllib.request.HTTPHandler):
        def http_open(self, req):
            return self.do_open(HTTPConnection, req)

    class HTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, req):
            return self.do_open(HTTPSConnection, req, context=self._context)

    cancellation.check()
    # Default proxy, redirect and certificate-verification handlers are retained.
    return urllib.request.build_opener(HTTPHandler(), HTTPSHandler()).open(request, timeout=timeout)
