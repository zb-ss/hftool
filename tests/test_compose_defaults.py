"""Static checks on docker/docker-compose.yml defaults."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMPOSE = ROOT / "docker" / "docker-compose.yml"


def _lines():
    return COMPOSE.read_text(encoding="utf-8").splitlines()


def _code_lines():
    return [line for line in _lines() if not line.lstrip().startswith("#")]


def test_auto_download_not_defaulted_to_one():
    assert "HFTOOL_AUTO_DOWNLOAD:-1" not in COMPOSE.read_text(encoding="utf-8")


def test_auto_download_has_no_assignment():
    assert not [line for line in _code_lines() if "HFTOOL_AUTO_DOWNLOAD=" in line]


def test_auto_download_is_bare_passthrough_in_every_service():
    services = [line for line in _lines() if re.match(r"^  hftool-[a-z]+:$", line)]
    passthrough = [line for line in _code_lines() if line.strip() == "- HFTOOL_AUTO_DOWNLOAD"]
    assert len(services) == 3
    assert len(passthrough) == len(services)


def test_input_literal_has_no_assignment():
    assert not [line for line in _code_lines() if "HFTOOL_INPUT_LITERAL=" in line]


def test_input_literal_is_bare_passthrough_in_every_service():
    services = [line for line in _lines() if re.match(r"^  hftool-[a-z]+:$", line)]
    passthrough = [line for line in _code_lines() if line.strip() == "- HFTOOL_INPUT_LITERAL"]
    assert len(services) == 3
    assert len(passthrough) == len(services)
