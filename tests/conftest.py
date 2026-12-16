"""Shared test fixtures: placement env isolation and an offline guard."""

import importlib.util
import ipaddress
import os
import socket
import sys
from pathlib import Path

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


@pytest.fixture(autouse=True)
def _isolate_input_literal_env():
    """Start every test without HFTOOL_INPUT_LITERAL and restore the original after."""
    saved = os.environ.pop("HFTOOL_INPUT_LITERAL", None)
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop("HFTOOL_INPUT_LITERAL", None)
        else:
            os.environ["HFTOOL_INPUT_LITERAL"] = saved


@pytest.fixture(autouse=True)
def _isolate_config_dir(tmp_path, monkeypatch):
    """Keep config and history in a per-test directory, never in the developer's real ~/.hftool."""
    from hftool.core.config import Config
    from hftool.core.history import History

    monkeypatch.setenv("HFTOOL_CONFIG", str(tmp_path / "hftool_config"))
    Config.reset()
    History.reset()
    yield
    Config.reset()
    History.reset()


@pytest.fixture(autouse=True)
def _reset_model_resolution_notes():
    """Model-resolution notes print once per process; let every test see them again."""
    from hftool.core.model_resolution import _reset_printed_notes

    _reset_printed_notes()
    yield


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


@pytest.fixture(scope="session")
def catalog_download_check():
    """Load the maintainer script scripts/check_catalog_downloads.py as a module."""
    path = Path(__file__).resolve().parents[1] / "scripts" / "check_catalog_downloads.py"
    spec = importlib.util.spec_from_file_location("check_catalog_downloads", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their module through sys.modules
    spec.loader.exec_module(module)
    return module
