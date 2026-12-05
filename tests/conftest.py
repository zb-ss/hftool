"""Shared test fixtures: placement env isolation and an offline guard."""

import ipaddress
import os
import socket

import pytest

# Variables that GPU-placement tests may leave behind in os.environ.
PLACEMENT_ENV_VARS = ("HFTOOL_MULTI_GPU", "HFTOOL_CPU_OFFLOAD", "HFTOOL_AUTO_PLACEMENT", "HFTOOL_GPU_PINNED",
                      "HFTOOL_PLANNED_MULTI_GPU")

_LOCAL_HOSTS = (None, "", "localhost")


@pytest.fixture(autouse=True)
def _isolate_placement_env():
    """Start every test without placement variables and restore the originals after."""
    saved = {name: os.environ.pop(name, None) for name in PLACEMENT_ENV_VARS}
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _is_local_host(host) -> bool:
    if isinstance(host, bytes):
        host = host.decode("ascii", "ignore")
    if host in _LOCAL_HOSTS:
        return True
    try:
        return ipaddress.ip_address(str(host).split("%")[0]).is_loopback
    except ValueError:
        return False


@pytest.fixture(autouse=True)
def _block_network(monkeypatch):
    """Fail any test that resolves or connects to a non-loopback address.

    Blocked targets are recorded and reported at teardown because production code
    often catches broad exceptions and would otherwise hide the failure.
    """
    blocked = []
    real_getaddrinfo = socket.getaddrinfo
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    message = "network access is blocked in the unit suite"

    def guarded_getaddrinfo(host, *args, **kwargs):
        if not _is_local_host(host):
            blocked.append(f"getaddrinfo({host!r})")
            raise OSError(message)
        return real_getaddrinfo(host, *args, **kwargs)

    def _check_address(sock, address):
        if sock.family not in (socket.AF_INET, socket.AF_INET6):
            return None
        host = address[0] if isinstance(address, tuple) and address else address
        if _is_local_host(host):
            return None
        return f"connect({host!r})"

    def guarded_connect(self, address):
        target = _check_address(self, address)
        if target:
            blocked.append(target)
            raise OSError(message)
        return real_connect(self, address)

    def guarded_connect_ex(self, address):
        target = _check_address(self, address)
        if target:
            blocked.append(target)
            raise OSError(message)
        return real_connect_ex(self, address)

    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    yield
    monkeypatch.undo()
    if blocked:
        pytest.fail("Unit test reached the network: " + ", ".join(blocked), pytrace=False)
