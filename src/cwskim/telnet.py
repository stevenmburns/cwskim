"""A minimal DX-cluster style telnet server: connect, give a call, receive spots.

Loggers (N1MM+, CW Skimmer clients, DXLab, ...) can point at it like any
cluster node. It only sends; commands typed by clients are ignored.
"""
from __future__ import annotations

import socket
import threading


class SpotServer:
    def __init__(self, port: int = 7300, host: str = "0.0.0.0", node: str = "cwskim"):
        self.node = node
        self.clients: list[socket.socket] = []
        self.lock = threading.Lock()
        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind((host, port))
        self.srv.listen(8)
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while True:
            try:
                conn, _ = self.srv.accept()
            except OSError:
                return
            threading.Thread(target=self._greet, args=(conn,), daemon=True).start()

    def _greet(self, conn: socket.socket) -> None:
        try:
            conn.sendall(f"Welcome to {self.node}\r\nPlease enter your call: ".encode())
            conn.settimeout(120)
            conn.recv(64)                       # the call; not checked
            conn.settimeout(None)
            conn.sendall(f"\r\nHello, spots from {self.node} follow.\r\n".encode())
        except OSError:
            conn.close()
            return
        with self.lock:
            self.clients.append(conn)

    def send(self, line: str) -> None:
        data = (line + "\r\n").encode()
        with self.lock:
            for c in list(self.clients):
                try:
                    c.sendall(data)
                except OSError:
                    self.clients.remove(c)
                    c.close()

    def close(self) -> None:
        self.srv.close()
        with self.lock:
            for c in self.clients:
                c.close()
            self.clients.clear()
