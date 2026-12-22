from __future__ import annotations

import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

DEFAULT_TASK_NAME = "HungrierHourlyRun"


def should_send_evening_digest(
    now: datetime,
    digest_hour: int,
    last_digest_date: str | None,
) -> bool:
    today = now.strftime("%Y-%m-%d")
    if now.hour < digest_hour:
        return False
    return last_digest_date != today


def write_hidden_runner_script(project_dir: Path, uv_executable: str) -> Path:
    data_dir = project_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    vbs_path = data_dir / "run_hidden.vbs"
    log_path = data_dir / "hourly.log"
    cmd = f'cmd /c cd /d "{project_dir}" && "{uv_executable}" run hungrier run >> "{log_path}" 2>&1'
    escaped_cmd = cmd.replace('"', '""')
    vbs_path.write_text(
        f'Set shell = CreateObject("WScript.Shell")\nshell.Run "{escaped_cmd}", 0, False\n',
        encoding="utf-8",
    )
    return vbs_path


def build_task_scheduler_xml(runner_script: Path, project_dir: Path) -> str:
    escaped_script = escape(str(runner_script))
    escaped_dir = escape(str(project_dir))
    return f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <Triggers>
    <TimeTrigger>
      <Repetition>
        <Interval>PT1H</Interval>
        <StopAtDurationEnd>false</StopAtDurationEnd>
      </Repetition>
      <StartBoundary>2026-01-01T09:00:00</StartBoundary>
      <Enabled>true</Enabled>
    </TimeTrigger>
  </Triggers>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <StartWhenAvailable>true</StartWhenAvailable>
    <RunOnlyIfNetworkAvailable>true</RunOnlyIfNetworkAvailable>
    <Hidden>true</Hidden>
    <Enabled>true</Enabled>
    <ExecutionTimeLimit>PT30M</ExecutionTimeLimit>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>wscript.exe</Command>
      <Arguments>//B //Nologo "{escaped_script}"</Arguments>
      <WorkingDirectory>{escaped_dir}</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
"""


def install_windows_task(project_dir: Path, task_name: str = DEFAULT_TASK_NAME) -> str:
    uv_path = shutil.which("uv") or "uv"
    runner_script = write_hidden_runner_script(project_dir, uv_path)
    xml = build_task_scheduler_xml(runner_script, project_dir)

    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".xml",
        encoding="utf-16",
        delete=False,
    ) as tmp:
        tmp.write(xml)
        xml_path = Path(tmp.name)

    try:
        result = subprocess.run(
            ["schtasks", "/Create", "/TN", task_name, "/XML", str(xml_path), "/F"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or result.stdout.strip())
        return result.stdout.strip() or f"Installed task {task_name}"
    finally:
        xml_path.unlink(missing_ok=True)


def uninstall_windows_task(task_name: str = DEFAULT_TASK_NAME) -> str:
    result = subprocess.run(
        ["schtasks", "/Delete", "/TN", task_name, "/F"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return result.stdout.strip() or f"Removed task {task_name}"
