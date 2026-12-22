from hungrier.runtime.ollama import (
    OllamaGateway,
    OllamaModelError,
    OllamaParseError,
    OllamaUnavailableError,
)
from hungrier.runtime.power import is_on_ac_power
from hungrier.runtime.scheduler import (
    build_task_scheduler_xml,
    install_windows_task,
    should_send_evening_digest,
    uninstall_windows_task,
)

__all__ = [
    "OllamaGateway",
    "OllamaModelError",
    "OllamaParseError",
    "OllamaUnavailableError",
    "build_task_scheduler_xml",
    "install_windows_task",
    "is_on_ac_power",
    "should_send_evening_digest",
    "uninstall_windows_task",
]
