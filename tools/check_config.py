from __future__ import annotations

import argparse
import ctypes
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from vs_solver import vs_solver


def read_simfile_value(simfile: Path, key: str) -> str | None:
    key = key.upper()
    for line in simfile.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.split("!", 1)[0].strip()
        if not s:
            continue
        parts = s.split(None, 1)
        if len(parts) >= 2 and parts[0].upper() == key:
            return parts[1].strip()
    return None


def decode_msg(msg):
    if not msg:
        return ""
    for enc in ("mbcs", "utf-8", "latin-1"):
        try:
            return msg.decode(enc, errors="replace")
        except Exception:
            pass
    return str(msg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--simfile", required=True)
    args = parser.parse_args()

    simfile = Path(args.simfile).resolve()
    print("simfile:", simfile)
    print("exists:", simfile.exists())

    print("INPUT:", read_simfile_value(simfile, "INPUT"))
    print("DLLFILE:", read_simfile_value(simfile, "DLLFILE"))

    solver = vs_solver()
    dll_path = solver.get_dll_path(str(simfile))
    print("dll_path:", dll_path)
    print("dll_exists:", Path(dll_path).exists())

    dll = ctypes.cdll.LoadLibrary(dll_path)
    ok = solver.get_api(dll)
    print("get_api:", ok)

    if not ok:
        print("get_api failed")
        return

    config = solver.read_configuration(str(simfile))
    print("configuration:", config)

    err = dll.vs_get_error_message()
    print("error_message:")
    print(decode_msg(err))


if __name__ == "__main__":
    main()