"""Regression checks for the Windows batch launcher."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAUNCHER = ROOT / "启动新闻分类系统.bat"


def test_batch_launcher_uses_crlf_and_ascii():
    data = LAUNCHER.read_bytes()
    assert data.startswith(b"@echo off\r\n")
    assert b"\n" not in data.replace(b"\r\n", b"")
    data.decode("ascii")
