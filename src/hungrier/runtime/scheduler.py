from __future__ import annotations

import getpass
import os
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

DEFAULT_TASK_NAME = "HungrierHourlyRun"
DEFAULT_BOT_TASK_NAME = "HungrierTelegramBot"
MAX_LOG_BYTES = 2 * 1024 * 1024


def should_send_evening_digest(
    now: datetime,
    digest_hour: int,
    last_digest_date: str | None,
) -> bool:
    today = now.strftime("%Y-%m-%d")
    if now.hour < digest_hour:
        return False
    return last_digest_date != today


def _ps_single_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _current_windows_user() -> str:
    domain = os.environ.get("USERDOMAIN", "").strip()
    username = os.environ.get("USERNAME", "").strip() or getpass.getuser()
    if domain and username:
        return f"{domain}\\{username}"
    return username


def _write_hidden_ps_vbs(
    project_dir: Path,
    uv_executable: str,
    ps1_name: str,
    vbs_name: str,
    log_name: str,
    hungrier_subcommand: str,
    wait: bool = False,
) -> Path:
    data_dir = project_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    ps1_path = data_dir / ps1_name
    log_path = data_dir / log_name
    ps1_content = (
        f"$projectDir = {_ps_single_quote(str(project_dir))}\n"
        f"$uvExe = {_ps_single_quote(uv_executable)}\n"
        f"$logFile = {_ps_single_quote(str(log_path))}\n"
        f"if ((Test-Path $logFile) -and ((Get-Item $logFile).Length -gt {MAX_LOG_BYTES})) {{\n"
        "  Move-Item -Force $logFile ($logFile + '.old')\n"
        "}\n"
        "Set-Location -LiteralPath $projectDir\n"
        f"& $uvExe run hungrier {hungrier_subcommand} *>> $logFile\n"
    )
    ps1_path.write_text(ps1_content, encoding="utf-8")

    vbs_path = data_dir / vbs_name
    escaped_ps1 = str(ps1_path).replace('"', '""')
    ps_cmd = f'powershell.exe -NoProfile -ExecutionPolicy Bypass -File ""{escaped_ps1}""'
    wait_flag = "True" if wait else "False"
    vbs_path.write_text(
        f'Set shell = CreateObject("WScript.Shell")\nshell.Run "{ps_cmd}", 0, {wait_flag}\n',
        encoding="utf-8",
    )
    return vbs_path


def write_hidden_runner_script(project_dir: Path, uv_executable: str) -> Path:
    return _write_hidden_ps_vbs(
        project_dir=project_dir,
        uv_executable=uv_executable,
        ps1_name="run_hourly.ps1",
        vbs_name="run_hidden.vbs",
        log_name="hourly.log",
        hungrier_subcommand="run",
        wait=False,
    )


def write_hidden_bot_script(project_dir: Path, uv_executable: str) -> Path:
    return _write_hidden_ps_vbs(
        project_dir=project_dir,
        uv_executable=uv_executable,
        ps1_name="run_bot.ps1",
        vbs_name="run_bot_hidden.vbs",
        log_name="bot.log",
        hungrier_subcommand="bot",
        wait=True,
    )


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


def build_bot_task_xml(
    runner_script: Path,
    project_dir: Path,
    user_id: str | None = None,
) -> str:
    escaped_script = escape(str(runner_script))
    escaped_dir = escape(str(project_dir))
    resolved_user = user_id if user_id is not None else _current_windows_user()
    user_block = f"\n      <UserId>{escape(resolved_user)}</UserId>" if resolved_user else ""
    return f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <Triggers>
    <LogonTrigger>
      <Enabled>true</Enabled>{user_block}
    </LogonTrigger>
  </Triggers>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>
    <RestartOnFailure>
      <Interval>PT1M</Interval>
      <Count>999</Count>
    </RestartOnFailure>
    <Hidden>true</Hidden>
    <Enabled>true</Enabled>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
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


def _register_task_xml(task_name: str, xml: str) -> str:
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


def _locate_uv() -> str:
    uv_path = shutil.which("uv")
    if not uv_path:
        raise RuntimeError("Could not locate 'uv' on PATH. Install uv before installing the task.")
    return uv_path


def install_windows_task(project_dir: Path, task_name: str = DEFAULT_TASK_NAME) -> str:
    runner_script = write_hidden_runner_script(project_dir, _locate_uv())
    xml = build_task_scheduler_xml(runner_script, project_dir)
    return _register_task_xml(task_name, xml)


def install_bot_task(project_dir: Path, task_name: str = DEFAULT_BOT_TASK_NAME) -> str:
    runner_script = write_hidden_bot_script(project_dir, _locate_uv())
    xml = build_bot_task_xml(runner_script, project_dir)
    return _register_task_xml(task_name, xml)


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
