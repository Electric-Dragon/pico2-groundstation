"""Non-blocking UDP transmitter for binary polytope packets (polytope3d.wire)."""

import socket


class PolytopeSender:
    """Sends encoded polytope3d.wire packets to a drone / planner over UDP."""

    def __init__(self, host: str, port: int):
        self.addr = (host, int(port))
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)
        self.sent = 0
        self.errors = 0

    def send(self, packet: bytes) -> bool:
        try:
            self._sock.sendto(packet, self.addr)
            self.sent += 1
            return True
        except OSError:
            self.errors += 1
            return False

    def close(self) -> None:
        self._sock.close()
