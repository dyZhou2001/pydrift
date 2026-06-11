from __future__ import annotations

import argparse
import json
import locale
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path


FILE_DIRECTIVES = {
    "FILEBASE",
    "INPUT",
    "INPUTARCHIVE",
    "ECHO",
    "FINAL",
    "LOGFILE",
    "ERDFILE",
}


def default_encoding() -> str:
    return locale.getpreferredencoding(False) or "utf-8"


def read_text_any(path: Path) -> str:
    for enc in ("utf-8-sig", "utf-8", default_encoding(), "latin-1"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(errors="replace")


def write_text_utf8(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def strip_comment(line: str) -> str:
    return line.split("!", 1)[0].strip()


def first_keyword(line: str) -> str | None:
    s = strip_comment(line)
    if not s:
        return None
    return s.split(None, 1)[0].upper()


def parse_set_macro(line: str):
    s = strip_comment(line)
    m = re.match(r"^SET_MACRO\s+(\$\([^)]+\)\$)\s*(.*)$", s, flags=re.I)
    if not m:
        return None
    return m.group(1), m.group(2).strip()


def parse_directive_value(lines: list[str], key: str) -> str | None:
    key = key.upper()
    value = None
    for line in lines:
        s = strip_comment(line)
        if not s:
            continue
        parts = s.split(None, 1)
        if len(parts) >= 2 and parts[0].upper() == key:
            value = parts[1].strip()
    return value


def build_builtin_macros(simfile_path: Path) -> dict[str, str]:
    now = datetime.now(timezone.utc)
    return {
        "$(TIMESTAMP)$": now.strftime("%Y-%m-%d_%H.%M.%S"),
        "$(TIMESTAMP_ISO8601)$": now.strftime("%Y%m%dT%H%M%S.%f")[:-3] + "Z",
        "$(PROCESS_ID)$": str(os.getpid()),
        "$(THREAD_ID)$": "0",
        "$(SIMFILE_FILENAME_RAW)$": str(simfile_path),
        "$(SIMFILE_FILENAME_LOCATION)$": str(simfile_path.parent),
        "$(SIMFILE_FILENAME_ABSOLUTE)$": str(simfile_path.resolve()),
        "$(SIMFILE_FILENAME_BASE)$": simfile_path.stem,
        "$(SIMFILE_FILENAME_EXTENSION)$": simfile_path.suffix.lstrip("."),
    }


def expand_macros(text: str | None, macros: dict[str, str]) -> str | None:
    if text is None:
        return None
    out = text
    for _ in range(30):
        old = out
        for k, v in macros.items():
            out = out.replace(k, v)
        if out == old:
            break
    return out


def parse_macros(lines: list[str], simfile_path: Path) -> dict[str, str]:
    macros = build_builtin_macros(simfile_path)
    for line in lines:
        parsed = parse_set_macro(line)
        if parsed:
            name, value = parsed
            macros[name] = value

    for _ in range(30):
        changed = False
        for k, v in list(macros.items()):
            nv = expand_macros(v, macros)
            if nv != v:
                macros[k] = nv
                changed = True
        if not changed:
            break

    return macros


def resolve_windowsish_path(path_text: str, simfile_dir: Path, datadir: str | None) -> Path:
    normalized = path_text.replace("/", "\\")
    p = Path(normalized)

    if re.match(r"^[A-Za-z]:\\", normalized):
        return Path(normalized)

    candidates = [simfile_dir / normalized, Path.cwd() / normalized]
    if datadir:
        candidates.append(Path(datadir) / normalized)

    for c in candidates:
        if c.exists():
            return c.resolve()

    return (simfile_dir / normalized).resolve()


def parse_port_count(value: str | None) -> int | None:
    if not value:
        return None
    nums = [int(x) for x in re.findall(r"-?\d+", value)]
    if not nums:
        return None
    return nums[-1]


def remove_old_activation_block(text: str) -> str:
    pattern = (
        r"\n*! BEGIN PYTHON_CARSIM_EXPLICIT_IO\n"
        r".*?"
        r"\n! END PYTHON_CARSIM_EXPLICIT_IO\n*"
    )
    return re.sub(pattern, "\n", text, flags=re.S)


def remove_final_end(text: str) -> str:
    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if lines and lines[-1].strip().upper() == "END":
        lines.pop()
    return "\n".join(lines).rstrip() + "\n"


def clean_existing_io_lines(text: str) -> str:
    kept = []
    for line in text.splitlines():
        s = strip_comment(line)
        if not s:
            kept.append(line)
            continue
        key = s.split()[0].upper()
        if key in {"IMPORT", "EXPORT"}:
            continue
        kept.append(line)
    return "\n".join(kept) + "\n"


def format_import_command(item: dict) -> str:
    variable = item["variable"]
    mode = item.get("mode", "REPLACE").upper()
    initial = item.get("initial", None)
    units = item.get("units", None)

    parts = ["IMPORT", variable, mode]
    if initial is not None:
        parts.append(str(initial))

    line = " ".join(parts)
    if units:
        line += f" ; UNITS = {units}"
    return line


def append_activation_block(par_text: str, activation: dict, clean_existing_io: bool) -> str:
    par_text = remove_old_activation_block(par_text)
    if clean_existing_io:
        par_text = clean_existing_io_lines(par_text)
    par_text = remove_final_end(par_text)

    block = [
        "! BEGIN PYTHON_CARSIM_EXPLICIT_IO",
        "! Generated by make_run_all_from_simfile.py",
        "! Explicit Import activation for Python external-control environment",
    ]

    for item in activation.get("imports", []):
        block.append(format_import_command(item))

    block.append("! Explicit Export activation for Python observations")
    for item in activation.get("exports", []):
        block.append(f"EXPORT {item['variable']}")

    block += [
        "! END PYTHON_CARSIM_EXPLICIT_IO",
        "END",
    ]

    return par_text + "\n" + "\n".join(block) + "\n"


def write_io_map_yaml(path: Path, activation: dict) -> None:
    lines = ["imports:"]
    for idx, item in enumerate(activation.get("imports", [])):
        lines += [
            f"  {item['name']}:",
            f"    index: {idx}",
            f"    variable: {item['variable']}",
        ]
        if "units" in item:
            lines.append(f"    units: {item['units']}")
        if "min" in item:
            lines.append(f"    min: {item['min']}")
        if "max" in item:
            lines.append(f"    max: {item['max']}")

    lines += ["", "exports:"]
    for idx, item in enumerate(activation.get("exports", [])):
        lines += [
            f"  {item['name']}:",
            f"    index: {idx}",
            f"    variable: {item['variable']}",
        ]
        if "units" in item:
            lines.append(f"    units: {item['units']}")

    write_text_utf8(path, "\n".join(lines) + "\n")


def rewrite_simfile(
    original_lines: list[str],
    target_simfile: Path,
    target_run_all: Path,
    output_prefix: Path,
    keep_gui_refresh: bool = False,
) -> None:
    output_prefix_str = str(output_prefix).replace("/", "\\")
    run_all_str = str(target_run_all).replace("/", "\\")

    inserted = False
    new_lines = []

    for line in original_lines:
        key = first_keyword(line)

        if key in FILE_DIRECTIVES:
            continue

        if key == "GUI_REFRESH_V" and not keep_gui_refresh:
            continue

        if key == "END":
            if not inserted:
                new_lines.extend([
                    "",
                    "! File directives rewritten for Python worker",
                    f"FILEBASE {output_prefix_str}",
                    f"INPUT {run_all_str}",
                    f"INPUTARCHIVE {output_prefix_str}_all.par",
                    f"ECHO {output_prefix_str}_echo.par",
                    f"FINAL {output_prefix_str}_end.par",
                    f"LOGFILE {output_prefix_str}_log.txt",
                    f"ERDFILE {output_prefix_str}.vs",
                    "",
                ])
                inserted = True
            new_lines.append("END")
            continue

        new_lines.append(line.rstrip("\n"))

    if not inserted:
        new_lines.extend([
            "",
            "! File directives rewritten for Python worker",
            f"FILEBASE {output_prefix_str}",
            f"INPUT {run_all_str}",
            f"INPUTARCHIVE {output_prefix_str}_all.par",
            f"ECHO {output_prefix_str}_echo.par",
            f"FINAL {output_prefix_str}_end.par",
            f"LOGFILE {output_prefix_str}_log.txt",
            f"ERDFILE {output_prefix_str}.vs",
            "END",
        ])

    write_text_utf8(target_simfile, "\n".join(new_lines) + "\n")


# def make_one_worker(
#     source_simfile: Path,
#     activation_config: Path,
#     out_dir: Path,
#     input_par_override: Path | None,
#     allow_placeholder_run_all: bool,
#     clean_existing_io: bool,
# ) -> None:
def make_one_worker(
    source_simfile: Path,
    activation_config: Path,
    out_dir: Path,
    input_par_override: Path | None,
    allow_placeholder_run_all: bool,
    clean_existing_io: bool,
    no_activate: bool,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    output_dir = out_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    original_text = read_text_any(source_simfile)
    lines = original_text.splitlines()

    macros = parse_macros(lines, source_simfile)

    input_raw = parse_directive_value(lines, "INPUT")
    datadir_raw = parse_directive_value(lines, "DATADIR")
    dllfile_raw = parse_directive_value(lines, "DLLFILE")
    ports_imp_raw = parse_directive_value(lines, "PORTS_IMP")
    ports_exp_raw = parse_directive_value(lines, "PORTS_EXP")

    datadir = expand_macros(datadir_raw, macros) if datadir_raw else None
    dllfile = expand_macros(dllfile_raw, macros) if dllfile_raw else None

    if input_par_override:
        source_input_par = input_par_override
    elif input_raw:
        source_input_par = resolve_windowsish_path(
            expand_macros(input_raw, macros),
            simfile_dir=source_simfile.parent,
            datadir=datadir,
        )
    else:
        source_input_par = None

    activation = json.loads(read_text_any(activation_config))
    expected_imp = parse_port_count(ports_imp_raw)
    expected_exp = parse_port_count(ports_exp_raw)

    if expected_imp is not None and expected_imp != len(activation.get("imports", [])):
        print(
            f"[WARN] PORTS_IMP suggests {expected_imp} import channels, "
            f"but activation_config has {len(activation.get('imports', []))}."
        )

    if expected_exp is not None and expected_exp != len(activation.get("exports", [])):
        print(
            f"[WARN] PORTS_EXP suggests {expected_exp} export channels, "
            f"but activation_config has {len(activation.get('exports', []))}."
        )

    target_run_all = out_dir / "Run_all.par"

    if source_input_par and source_input_par.exists():
        shutil.copy2(source_input_par, target_run_all)
        source_note = str(source_input_par)
    elif allow_placeholder_run_all:
        placeholder = [
            "PARSFILE",
            "! Placeholder Run_all.par for scaffolding only.",
            "! Replace this file with the real Run_all.par generated by CarSim.",
            "! This placeholder cannot run a real VS Math Model.",
            "END",
            "",
        ]
        write_text_utf8(target_run_all, "\n".join(placeholder))
        source_note = "PLACEHOLDER"
    else:
        raise FileNotFoundError(
            "Cannot find the Parsfile referenced by simfile INPUT.\n"
            f"INPUT raw:      {input_raw}\n"
            f"INPUT resolved: {source_input_par}\n\n"
            "Run this script on the CarSim Windows machine where that path exists, "
            "or pass --input-par path\\to\\Run_all.par, "
            "or use --allow-placeholder-run-all only to test folder generation."
        )

    # par_text = read_text_any(target_run_all)
    # par_text = append_activation_block(par_text, activation, clean_existing_io)
    # write_text_utf8(target_run_all, par_text)
    if not no_activate:
        par_text = read_text_any(target_run_all)
        par_text = append_activation_block(par_text, activation, clean_existing_io)
        write_text_utf8(target_run_all, par_text)
    else:
        print("[INFO] --no-activate enabled: Run_all.par is copied without modifying IMPORT/EXPORT.")

    target_simfile = out_dir / "simfile.sim"
    output_prefix = output_dir / "LastRun"

    rewrite_simfile(
        original_lines=lines,
        target_simfile=target_simfile,
        target_run_all=target_run_all,
        output_prefix=output_prefix,
    )

    write_io_map_yaml(out_dir / "io_map.yaml", activation)

    report = {
        "source_simfile": str(source_simfile),
        "resolved_input_par": str(source_input_par) if source_input_par else None,
        "input_source_used": source_note,
        "dllfile_from_simfile": dllfile,
        "worker_dir": str(out_dir),
        "generated_simfile": str(target_simfile),
        "generated_run_all": str(target_run_all),
        "generated_io_map": str(out_dir / "io_map.yaml"),
        "output_prefix": str(output_prefix),
        "PORTS_IMP_raw": ports_imp_raw,
        "PORTS_EXP_raw": ports_exp_raw,
        "expected_import_count_from_simfile": expected_imp,
        "expected_export_count_from_simfile": expected_exp,
        "activation_import_count": len(activation.get("imports", [])),
        "activation_export_count": len(activation.get("exports", [])),
        "important_note": "If input_source_used is PLACEHOLDER, the files are for workflow scaffolding only and cannot run CarSim.",
    }
    write_text_utf8(out_dir / "generation_report.json", json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create worker Run_all.par, explicit Import/Export activation, io_map.yaml, and rewritten simfile."
    )
    parser.add_argument("--simfile", required=True)
    parser.add_argument("--activation", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--input-par", default=None)
    parser.add_argument("--allow-placeholder-run-all", action="store_true")
    parser.add_argument("--clean-existing-io", action="store_true")
    parser.add_argument(
    "--no-activate",
    action="store_true",
    help="Only copy Run_all.par and rewrite simfile; do not modify IMPORT/EXPORT.",
)
    args = parser.parse_args()

    make_one_worker(
        source_simfile=Path(args.simfile).resolve(),
        activation_config=Path(args.activation).resolve(),
        out_dir=Path(args.out_dir).resolve(),
        input_par_override=Path(args.input_par).resolve() if args.input_par else None,
        allow_placeholder_run_all=args.allow_placeholder_run_all,
        clean_existing_io=args.clean_existing_io,
        no_activate=args.no_activate,
    )


if __name__ == "__main__":
    main()
