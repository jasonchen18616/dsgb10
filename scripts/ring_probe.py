"""Read-only switchless endpoint probe. Sent to each worker by fleet-doctor.py."""
import ipaddress
import re
import subprocess
from pathlib import Path


def fleet_paths(file, rank):
    """Keep only the device names and this rank's addresses. Never source a fleet file."""
    file = Path(file).expanduser()
    if not file.is_file():
        raise ValueError("expected a regular fleet file")
    keys = {}
    with file.open() as stream:
        data = stream.read(65537)
    if len(data) > 65536:
        raise ValueError("oversized fleet file")
    for line in data.splitlines():
        key, sep, value = line.partition("#")[0].strip().partition("=")
        if sep and re.fullmatch(rf"(NEXT|PREV)_DEV[01]|RANK{rank}_(NEXT|PREV)_IP[01]", key):
            if key in keys:
                raise ValueError("duplicate fleet key")
            keys[key] = value
    if not keys:
        raise ValueError("no ring device or IP keys found")
    return {side: [(keys.get(f"{side}_DEV{i}"), keys.get(f"RANK{rank}_{side}_IP{i}"))
                   for i in (0, 1)] for side in ("NEXT", "PREV")}


def live_fleet(proc, rank):
    args = (proc / "cmdline").read_bytes().decode().split("\0")
    if args.count("--rank") != 1 or args[args.index("--rank") + 1] != str(rank):
        raise ValueError("unexpected rank")
    fleet_args = [i for i, arg in enumerate(args) if arg == "--fleet"]
    if fleet_args:
        name = args[fleet_args[-1] + 1]
        if not name:
            raise ValueError("empty --fleet path")
        # /proc/self/fd and /dev/fd denote the engine's descriptors, not the doctor's.
        if re.fullmatch(r"/(?:proc/self|dev)/fd/[0-9]+", name):
            return proc / "fd" / Path(name).name
        if name == "~" or name.startswith("~/"):
            return Path(name).expanduser()
        return proc / "cwd" / name
    return (proc / "exe").resolve(strict=True).with_name("fleet.conf")


def read(path):
    try:
        return path.read_text().strip()
    except (OSError, UnicodeError):
        return ""


def active_mtu(dev):
    # The verbs active MTU is not necessarily exposed as a sysfs attribute.
    try:
        result = subprocess.run(["ibv_devinfo", "-d", dev, "-i", "1"], timeout=2,
                                capture_output=True, text=True)
        m = re.search(r"active_mtu:\s*(\d+)", result.stdout)
        if result.returncode == 0 and m and int(m[1]) in (256, 512, 1024, 2048, 4096):
            return int(m[1])
    except (OSError, subprocess.TimeoutExpired, UnicodeError):
        pass
    return None


def net_mtu(port, address, sys_class):
    # Follow the IPv4-mapped RoCE v2 GID to its netdev, including VLAN interfaces.
    try:
        target = ipaddress.IPv4Address(address)
    except ValueError:
        return None
    matches = set()
    for gid in (port / "gids").glob("*"):
        if read(port / "gid_attrs/types" / gid.name) != "RoCE v2":
            continue
        try:
            if ipaddress.IPv6Address(read(gid)).ipv4_mapped == target:
                matches.add(read(port / "gid_attrs/ndevs" / gid.name))
        except ValueError:
            continue
    if len(matches) == 1:
        name = matches.pop()
        if name and name not in (".", "..") and "/" not in name:
            mtu = read(sys_class / "net" / name / "mtu")
            if mtu.isdecimal() and int(mtu) > 0:
                return int(mtu)
    return None


def probe_ring(rank, paths, sys_class=Path("/sys/class"), proc_root=Path("/proc")):
    """Use a supplied map or the on-disk fleet selected by the running rank."""
    if paths is None:
        try:
            pids = subprocess.check_output(["pgrep", "-x", "dsgb10_rank"], timeout=2, text=True).split()
            if len(pids) != 1:
                return {"error": "expected one running rank"}
            file = live_fleet(proc_root / pids[0], rank)
            paths = fleet_paths(file, rank)
        except (OSError, IndexError, ValueError, RuntimeError, subprocess.SubprocessError):
            return {"error": "cannot resolve the running rank and its fleet file"}

    ib = sys_class / "infiniband"
    mtus = {}

    def endpoint(dev, address):
        if not dev or "/" in dev or dev in (".", ".."):
            return {}
        port = ib / dev / "ports/1"
        if not port.is_dir():
            return {}
        try:
            bdf = (ib / dev / "device").resolve(strict=True).name
        except (OSError, RuntimeError):
            bdf = ""
        pci = re.fullmatch(r"([0-9a-f]{4,}):[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", bdf.lower())
        if dev not in mtus:
            mtus[dev] = active_mtu(dev)
        return {"dev": dev, "domain": pci[1] if pci else None,
                "net_mtu": net_mtu(port, address, sys_class), "active_mtu": mtus[dev]}

    return {side: [endpoint(*path) for path in paths[side]] for side in ("NEXT", "PREV")}
