"""Tests for the handoff report generator (no network)."""
import socket
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import handoff_report as hr  # noqa: E402


def sample_state():
    return {
        "when": "2026-12-21 09:00:00",
        "git": {"head": "abc1234", "branch": "main", "status": "",
                "ahead_behind": "0\t0", "remote": "https://example/repo.git",
                "recent": ["abc1234 last", "def5678 previous"]},
        "services": {"ComfyUI": {"port": 8188, "up": True},
                     "InvokeAI": {"port": 9090, "up": False}},
        "alonso": {"checked": True, "host": "1@100.70.231.35", "reachable": True,
                   "detail": "OK"},
        "characters": [{"id": "claymore", "fresh": True, "current": "aaa", "sheets": "aaa"},
                       {"id": "knight_operator_v6", "fresh": False, "current": "bbb",
                        "sheets": "aaa"}],
    }


def test_render_contains_status_and_plan():
    text = hr.render(sample_state(), "## Plan\n- fix the crown")
    assert "abc1234" in text
    assert "synchronized" in text
    assert "| ComfyUI | 8188 | UP |" in text
    assert "| InvokeAI | 9090 | down |" in text
    assert "reachable" in text
    assert "| claymore | yes |" in text
    assert "| knight_operator_v6 | STALE |" in text
    assert "fix the crown" in text
    assert "pytest scripts -q" in text


def test_render_flags_dirty_and_diverged():
    st = sample_state()
    st["git"]["status"] = " M file.py"
    st["git"]["ahead_behind"] = "1\t2"
    text = hr.render(st)
    assert "DIRTY" in text
    assert "ahead/behind: 1\t2" in text


def test_render_without_alonso_check():
    st = sample_state()
    st["alonso"] = {"checked": False}
    text = hr.render(st)
    assert "not checked" in text


def test_port_open_detects_listener():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    try:
        assert hr.port_open(port) is True
    finally:
        srv.close()
    assert hr.port_open(port, timeout=0.2) is False


def test_git_state_reads_repository():
    g = hr.git_state()
    assert len(g["head"]) >= 7
    assert g["branch"] == "main"
