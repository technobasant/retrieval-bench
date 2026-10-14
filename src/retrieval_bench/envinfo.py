"""What the numbers were measured on: host, Docker VM, engine versions, neighbours."""

from __future__ import annotations

import json
import platform
import subprocess
from typing import Any

OURS = ("rbench-pgvector", "rbench-qdrant", "rbench-opensearch")


def _run(*cmd: str) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


def _sysctl(key: str) -> str:
    try:
        return _run("sysctl", "-n", key)
    except (OSError, subprocess.CalledProcessError):
        return ""


def _mem_bytes(usage: str) -> int:
    """'1.5GiB / 5GiB' -> bytes of the first figure."""
    value = usage.split("/")[0].strip()
    units = {"KiB": 2**10, "MiB": 2**20, "GiB": 2**30, "B": 1}
    for unit, mult in units.items():
        if value.endswith(unit):
            return int(float(value[: -len(unit)]) * mult)
    return 0


def container_mem_bytes(name: str) -> int:
    return _mem_bytes(_run("docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", name))


def du_bytes(container: str, path: str) -> int:
    return int(_run("docker", "exec", container, "du", "-sb", path).split()[0])


def power() -> dict[str, Any]:
    """Power source and Low Power Mode. On battery this machine throttles the CPU, which
    tripled pgvector's latency between two runs; timed runs refuse to start on battery."""
    try:
        batt = _run("pmset", "-g", "batt")
        custom = _run("pmset", "-g")
    except (OSError, subprocess.CalledProcessError):
        return {"source": "unknown", "low_power_mode": None}
    source = "AC" if "AC Power" in batt.splitlines()[0] else "battery"
    low = any(
        line.split()[:1] == ["lowpowermode"] and line.split()[1] == "1"
        for line in custom.splitlines()
    )
    return {"source": source, "low_power_mode": low}


def require_ac() -> dict[str, Any]:
    state = power()
    if state["source"] == "battery" or state["low_power_mode"]:
        raise SystemExit(f"timed runs need AC power and Low Power Mode off; now {state}")
    return state


def neighbours() -> dict[str, Any]:
    """Other containers sharing the Docker VM. Counted, not named: they belong to
    unrelated projects and only matter as background load."""
    rows = _run("docker", "stats", "--no-stream", "--format", "{{json .}}").splitlines()
    others = [json.loads(r) for r in rows]
    others = [o for o in others if o["Name"] not in OURS]
    return {
        "containers": len(others),
        "mem_bytes": sum(_mem_bytes(o["MemUsage"]) for o in others),
        "cpu_percent": round(sum(float(o["CPUPerc"].rstrip("%")) for o in others), 1),
    }


def collect() -> dict[str, Any]:
    info = json.loads(_run("docker", "info", "--format", "{{json .}}"))
    images = {
        c: _run("docker", "inspect", "--format", "{{.Config.Image}}", c)
        for c in OURS
        if _run("docker", "ps", "-q", "-f", f"name=^{c}$")
    }
    return {
        "host_cpu": _sysctl("machdep.cpu.brand_string") or platform.processor(),
        "host_cores": _sysctl("hw.ncpu"),
        "host_mem_bytes": int(_sysctl("hw.memsize") or 0),
        "host_os": f"{platform.system()} {platform.mac_ver()[0] or platform.release()}",
        "python": platform.python_version(),
        "docker_server": info.get("ServerVersion"),
        "docker_vm_cpus": info.get("NCPU"),
        "docker_vm_mem_bytes": info.get("MemTotal"),
        "engine_images": images,
        "neighbours": neighbours(),
        "power": power(),
    }
