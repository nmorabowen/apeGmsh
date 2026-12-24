"""``pid_alive`` — is a recorded PID still a live process? (ADR 0095 S5j).

Read by the habitat lock (``.apegmsh/busy.json``) so a crashed replay
does not hold the lock. It lived in ``_host_state`` beside the Qt host's
``host.json``, which left in V5 (2026-12-16); the check itself stays.
"""

from __future__ import annotations

import os
from typing import Any

# Windows: OpenProcess fails with ACCESS_DENIED for live processes we
# cannot query; INVALID_PARAMETER for a non-existent PID.
_ERROR_ACCESS_DENIED = 5
# GetExitCodeProcess reports STILL_ACTIVE until the process exits.
_STILL_ACTIVE = 259
# Largest value either platform treats as a PID (a Windows DWORD; POSIX
# pid_t is narrower still). A bigger number came from a corrupt file, and
# ctypes would silently wrap it onto an unrelated PID.
_PID_MAX = 0xFFFFFFFF

_kernel32: Any = None


def _win_kernel32() -> Any:
    """A private ``kernel32`` loaded with ``use_last_error=True``.

    Not ``ctypes.windll.kernel32``: that object is shared by the whole
    process, so its ``argtypes`` are not ours to set, and a raw
    ``GetLastError`` call can read an error left by ctypes' own
    intervening calls instead of the one ``OpenProcess`` set.
    """
    global _kernel32
    if _kernel32 is None:
        import ctypes
        from ctypes import wintypes

        lib = ctypes.WinDLL(  # type: ignore[attr-defined]
            "kernel32", use_last_error=True
        )
        lib.OpenProcess.argtypes = [
            wintypes.DWORD,
            wintypes.BOOL,
            wintypes.DWORD,
        ]
        lib.OpenProcess.restype = wintypes.HANDLE
        lib.GetExitCodeProcess.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.DWORD),
        ]
        lib.GetExitCodeProcess.restype = wintypes.BOOL
        lib.CloseHandle.argtypes = [wintypes.HANDLE]
        lib.CloseHandle.restype = wintypes.BOOL
        _kernel32 = lib
    return _kernel32


def pid_alive(pid: int) -> bool:
    """True if *pid* appears to be a live process."""
    if pid <= 0 or pid > _PID_MAX:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel32 = _win_kernel32()
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid)
        )
        if not handle:
            err = ctypes.get_last_error()  # type: ignore[attr-defined]
            if err == _ERROR_ACCESS_DENIED:
                return True
            # INVALID_PARAMETER (87) and friends → treat as dead.
            return False
        # An exited process whose handle someone still holds (a parent's
        # ``Popen``) can still be opened, so the exit code decides. One
        # that exited with code 259 (STILL_ACTIVE) still reads as alive.
        try:
            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == _STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OSError, OverflowError):
        return False
    return True
