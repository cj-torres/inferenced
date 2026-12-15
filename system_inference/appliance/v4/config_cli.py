"""Grouped settings for the user daemon and the SDK."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

from ... import settings
from ...config import DEFAULTS, LIMIT_MAX
from ...protocol import Fault

GROUPS = {
    "Workers": {
        "max-sessions": "Resident worker slots",
        "idle-seconds": "Idle worker lifetime",
        "lease-seconds": "Broker lease lifetime",
        "load-timeout-seconds": "Worker startup deadline",
        "worker-cooldown-seconds": "Pause after a failed load",
        "cancel-grace-ms": "Grace period after cancellation",
        "threads": "Certified CPU threads (fixed)",
    },
    "Memory and scheduling": {
        "memory-bytes": "Broker RAM budget",
        "background-memory-reserve": "RAM reserved for interactive work",
        "background-cpu-pressure": "Pause background work above this %",
        "device-memory-reserve": "Free accelerator memory reserve",
        "device-budget": "Memory budget per accelerator",
    },
    "Connections and jobs": {
        "max-connections": "Concurrent connections",
        "connections-per-uid": "Connections per user",
        "requests-per-uid": "Outstanding requests per user",
        "queue-total": "Broker queue length",
        "queue-bytes": "Broker queue size",
    },
}
DESCRIPTIONS = {k: text for group in GROUPS.values() for k, text in group.items()}
SIZES = {"queue-bytes", "device-memory-reserve", "background-memory-reserve", "memory-bytes", "device-budget"}
EXAMPLES = """Examples
  inference config get max-sessions
  inference config set idle-seconds 900 --dry-run
  inference config set memory-bytes 16G
  inference config reset client-socket"""


def common_flags(parser):
    parser.add_argument("--socket", metavar="PATH", default=argparse.SUPPRESS, help="Check the broker socket path")
    parser.add_argument("--config", type=Path, default=argparse.SUPPRESS, metavar="FILE",
                        help="User daemon config.json for saved limits")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--json", default=argparse.SUPPRESS, action="store_true", help="Write JSON")
    group.add_argument("--format", default=argparse.SUPPRESS, choices=("plain", "json"),
                       help="Readable text or one JSON document")


def add_commands(parser):
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.description = "Show saved settings, change limits and choose the client socket."
    parser.usage = "%(prog)s [OPTIONS] [list | get KEY | set KEY VALUE | reset KEY]"
    parser.epilog = "\n\n".join([
        "Client\n  client-socket                 Preferred Unix socket",
        *[title + "\n" + "\n".join(f"  {key:<30}{text}" for key, text in group.items())
          for title, group in GROUPS.items()], EXAMPLES])
    common_flags(parser)
    parser.set_defaults(setting=None, device=None, dry_run=False, config=None, format=None)
    sub = parser.add_subparsers(dest="config_action", metavar="ACTION")
    for name, help_text in (("list", "List settings (default)"), ("get", "Inspect one setting"),
                           ("set", "Change one value"), ("reset", "Restore a default")):
        command = sub.add_parser(name, help=help_text, description=help_text + ". See inference config --help for keys.")
        common_flags(command)
        if name != "list":
            command.add_argument("setting", metavar="KEY")
            command.add_argument("--device", metavar="ID", help="Accelerator ID for device-budget")
        if name == "set":
            command.add_argument("value", metavar="VALUE", help="Whole number, size (8G, 512M), or socket path")
        if name in ("set", "reset"):
            command.add_argument("--dry-run", action="store_true", help="Validate without applying the change")


def parse_value(key, text):
    if key == "client-socket":
        if (not Path(text).is_absolute() or not Path(text).name or not text.isprintable()
                or len(os.fsencode(text)) > 107):
            raise ValueError("Use an absolute Unix socket path up to 107 bytes.")
        return text
    if key in SIZES:
        match = re.fullmatch(r"([0-9]{1,15})([KMGT]?)", text.upper())
        if not match:
            raise ValueError(f"{key} expects bytes or a size such as 512M or 8G.")
        value = int(match[1]) * {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}[match[2]]
    elif re.fullmatch(r"[0-9]{1,15}", text):
        value = int(text)
    else:
        raise ValueError(f"{key} expects a whole number.")
    low = 0 if key == "background-cpu-pressure" else 1
    if key in {"device-budget", "memory-bytes"}:
        low = 64 * 1024**2
    high = 100 if key == "background-cpu-pressure" else LIMIT_MAX.get(key.replace("-", "_"), 2**40)
    if not low <= value <= high:
        raise ValueError(f"{key} must be between {display(key, low)} and {display(key, high)}.")
    return value


def display(key, value):
    if value is None:
        return {"client-socket": "automatic", "device-budget": "unset"}.get(key, "unknown")
    if key in SIZES:
        return byte_size(value)
    return str(value)


def byte_size(n):
    for unit in ('B', 'KiB', 'MiB', 'GiB', 'TiB'):
        if abs(n) < 1024 or unit == 'TiB':
            return f'{n:g} {unit}' if unit == 'B' else f'{n:.2f} {unit}'
        n /= 1024


def table(headers, rows, empty):
    if not rows:
        return empty
    cells = [[str(v) if v is not None else '—' for v in row] for row in rows]
    widths = [max(map(len, col)) for col in zip(headers, *cells)]
    return '\n'.join('  '.join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip()
                     for row in [headers, *cells])


def inspect(args, path, doc):
    key = args.setting
    if key == "client-socket":
        return {"setting": key, "value": doc.get("socket"), "default": None, "file": str(path),
                "environment": os.environ.get("INFERENCE_SOCKET") or None}
    broker = settings.validate_broker(path, doc)
    if args.socket and args.socket != broker["socket_path"]:
        raise ValueError("The selected --socket does not match this broker. Select its file with --config.")
    if not key:
        client = settings.client_file()
        return {"file": str(path), "socket": broker["socket_path"], "client_file": str(client),
                "client_socket": settings.read_document(client, optional=True).get("socket"),
                "environment": os.environ.get("INFERENCE_SOCKET") or None,
                "limits": {k.replace("_", "-"): v for k, v in broker["limits"].items()},
                "overrides": [k.replace("_", "-") for k in doc.get("limits", {})],
                "device_budgets": broker["device_budgets"]}
    if key == "device-budget":
        if not args.device:
            from ...hardware import discover
            return {"file": str(path), "device_budgets": broker["device_budgets"],
                    "devices": {d.id: d.model for d in discover() if d.accessible and d.kind != "cpu"}}
        return {"setting": key, "device": args.device, "value": broker["device_budgets"].get(args.device),
                "default": None, "file": str(path)}
    field = key.replace("-", "_")
    return {"setting": key, "value": broker["limits"][field],
            "default": DEFAULTS[field],
            "explicit": field in doc.get("limits", {}), "file": str(path)}


def run(args):
    key = args.setting
    if key is not None and key not in (*DESCRIPTIONS, "client-socket"):
        raise ValueError("Unknown setting. Run inference config --help for available keys.")
    if args.device is not None and (key != "device-budget" or not 1 <= len(args.device) <= 128
                                    or not args.device.isprintable() or args.device.strip() != args.device):
        raise ValueError("Use --device ID only with device-budget and a valid accelerator ID.")
    client = key == "client-socket"
    writing = args.config_action in ("set", "reset")
    if client:
        if args.config or args.socket:
            raise ValueError("client-socket always targets the current user's SDK preferences. Omit --config and --socket.")
        path = settings.client_file()
    else:
        service = args.config or settings.service_file()
        if not service.exists():
            raise ValueError(f"No user configuration at {service}. Use inference config --config FILE or inferenced-init.")
        path = settings.broker_file(service)
    if not writing:
        return inspect(args, path, settings.read_document(path, optional=client))
    if key == "threads":
        raise ValueError("This release certifies two CPU threads. This value is read-only.")
    if key == "device-budget" and not args.device:
        raise ValueError("Supply --device ID. Run inference config get device-budget to list accelerators.")
    value = parse_value(key, args.value) if args.config_action == "set" else None

    def change(doc):
        previous = inspect(args, path, doc)
        if client:
            group, field = doc, "socket"
        elif key == "device-budget":
            group, field = doc.setdefault("device_budgets", {}), args.device
        else:
            group, field = doc.setdefault("limits", {}), key.replace("-", "_")
        if value is None:
            group.pop(field, None)
        else:
            group[field] = value
        current = inspect(args, path, doc)
        changed = current != previous
        return {**current, "previous": previous["value"], "dry_run": args.dry_run,
                "changed": changed, "restart_required": changed and not client}

    if args.dry_run:
        return change(settings.read_document(path, optional=client))
    return settings.edit(path, change, client=client)


def render(args, result):
    key = args.setting
    if key == "device-budget" and not args.device:
        budgets, devices = result["device_budgets"], result["devices"]
        return table(["DEVICE ID", "MODEL", "BUDGET"],
                     [(did, devices.get(did), display(key, budgets.get(did))) for did in sorted(devices.keys() | budgets.keys())],
                     "No configured or accessible accelerators.")
    if key:
        label = key + ("  " + args.device if args.device else "")
        new = display(key, result["value"])
        if args.config_action == "get":
            description = DESCRIPTIONS.get(key, "Preferred client socket")
            lines = [f"{label}  {new}", description]
            if key != "threads":
                lines.append(f"Reset value  {display(key, result['default'])}")
            if "explicit" in result:
                lines.append("Source       " + ("Saved override" if result["explicit"] else "Broker default"))
        else:
            verb = "Preview" if result["dry_run"] else "Saved" if result["changed"] else "Unchanged"
            lines = [f"{verb}  {label}  {display(key, result['previous'])} → {new}"]
        lines.append(result["file"])
        if result.get("restart_required") and not result["dry_run"]:
            lines.extend(["Takes effect the next time this daemon starts.",
                          f"For the user unit run systemctl --user restart {settings.USER_UNIT}"])
        if key == "memory-bytes":
            lines.append("The systemd MemoryMax ceiling also applies. This command only sets the broker budget.")
        if key == "client-socket" and result.get("changed") and not result["dry_run"]:
            lines.append("Applies on the next client connection.")
        if result.get("environment"):
            lines.append("INFERENCE_SOCKET takes precedence over the saved socket.")
        return "\n".join(lines)
    lines = ["InferenceD settings", f"Broker   {result['file']}", f"Socket   {result['socket']}",
             f"Client   {result['client_file']}", "", "Client",
             f"  client-socket                 {display('client-socket', result['client_socket'])}"]
    if result["environment"]:
        lines.append(f"  INFERENCE_SOCKET              {result['environment']} (override)")
    for title, group in GROUPS.items():
        lines.extend(["", title])
        for name in group:
            if name == "device-budget":
                lines.append("  device-budget                 Run inference config get device-budget")
                for device, budget in result["device_budgets"].items():
                    lines.append(f"    {device}  {byte_size(budget)}")
                continue
            value = display(name, result["limits"][name])
            origin = "saved" if name in result["overrides"] else "default"
            lines.append(f"  {name:<30}{value:<13}{origin}")
    lines.extend(["", "Saved broker limits take effect at startup. See inference config --help.",
                  "Use inference config set KEY VALUE or reset KEY. Add --dry-run to preview."])
    return "\n".join(lines)


def main(args):
    as_json = args.json or args.format == "json" or (args.format is None and not sys.stdout.isatty())
    try:
        result = run(args)
    except (Fault, OSError, ValueError) as error:
        fault = error if isinstance(error, Fault) else Fault("PROTOCOL_ERROR", str(error))
        message = json.dumps({"ok": False, "error": fault.public()}) if as_json else f"Error  {fault.message}"
        print(message, file=sys.stderr)
        return 5 if fault.code == "UNAUTHORIZED" else 2
    print(json.dumps(result) if as_json else render(args, result))
    return 0
