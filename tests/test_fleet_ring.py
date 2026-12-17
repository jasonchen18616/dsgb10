"""Offline fixtures for scripts/fleet-doctor.py --check-ring. No cluster required."""
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import ring_probe

spec = importlib.util.spec_from_file_location("doctor", SCRIPTS / "fleet-doctor.py")
doctor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(doctor)


def fleet(case):
    """A and B reuse the first device on two edges. Only A mixes MTUs."""
    nodes = [{"ring": {}} for _ in range(4)]
    for rank in range(4):
        for side, edge in (("NEXT", rank), ("PREV", (rank - 1) % 4)):
            paths = []
            for i in range(2):
                rail = 0 if case in ("A", "B") and edge % 2 else i
                small = case == "small" or (case == "A" and rail == 1)
                paths.append(dict(dev=side + str(rail), domain=("0000", "0002")[rail],
                                  net_mtu=1500 if small else 9000, active_mtu=1024 if small else 4096))
            nodes[rank]["ring"][side] = paths
    return nodes


def statuses(nodes):
    return [tuple(link[k]["status"] for k in ("pci", "peer_mtu", "rail_mtu"))
            for link in doctor.ring_report(nodes, [])]


class RingTests(unittest.TestCase):
    def test_site_cases(self):
        good = ("PASS", "PASS", "PASS")
        reused = ("WARN", "PASS", "PASS")
        mixed = ("PASS", "PASS", "WARN")
        self.assertEqual(statuses(fleet("A")), [mixed, reused] * 2)
        self.assertEqual(statuses(fleet("B")), [good, reused] * 2)
        self.assertEqual(statuses(fleet("C")), [good] * 4)
        self.assertEqual(statuses(fleet("small")), [good] * 4)

    def test_distinct_devices_same_domain_at_one_end(self):
        nodes = fleet("C")
        nodes[0]["ring"]["PREV"][1]["domain"] = "0000"
        self.assertEqual(statuses(nodes)[3], ("WARN", "PASS", "PASS"))
        finding = doctor.ring_report(nodes, [])[3]["pci"]["findings"][0]
        self.assertEqual(finding["where"], "PREV")
        self.assertIn("0000", finding["detail"])

    def test_peer_mismatch_independent_of_local_rails(self):
        for field, small in (("net_mtu", 1500), ("active_mtu", 1024)):
            nodes = fleet("C")
            for path in nodes[0]["ring"]["PREV"]:
                path[field] = small
            self.assertEqual(statuses(nodes)[3], ("PASS", "WARN", "PASS"))
            self.assertEqual(statuses(nodes)[:3], [("PASS",) * 3] * 3)

    def test_missing_evidence(self):
        nodes = fleet("C")
        nodes[1]["ring"]["PREV"][0]["active_mtu"] = None
        nodes[1]["ring"]["NEXT"][0]["domain"] = None
        self.assertEqual(statuses(nodes)[0], ("PASS", "UNKNOWN", "UNKNOWN"))
        self.assertEqual(statuses(nodes)[1], ("UNKNOWN", "PASS", "PASS"))
        self.assertEqual(statuses(nodes[:3])[3], ("UNKNOWN",) * 3)

    def test_probe_and_gid_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ib = root / "infiniband/dev0"
            pci = root / "0002:01:00.0"
            pci.mkdir()
            ib.mkdir(parents=True)
            (ib / "device").symlink_to(pci)
            port = ib / "ports/1"
            for file, value in {"gids/5": "::ffff:c000:201", "gid_attrs/types/5": "RoCE v2",
                                "gid_attrs/ndevs/5": "vlan0", "gids/1": "::ffff:c000:202",
                                "gid_attrs/types/1": "RoCE v2", "gid_attrs/ndevs/1": "other"}.items():
                (port / file).parent.mkdir(parents=True, exist_ok=True)
                (port / file).write_text(value)
            (root / "net/vlan0").mkdir(parents=True)
            (root / "net/vlan0/mtu").write_text("9000\n")
            config = root / "fleet.conf"
            config.write_text("NEXT_DEV0=dev0  # comment\nRANK3_NEXT_IP0=192.0.2.1\nWEIGHTS=private\n")
            paths = ring_probe.fleet_paths(config, 3)
            self.assertNotIn("private", repr(paths))
            info = subprocess.CompletedProcess([], 0, "active_mtu: 4096 (5)\n")
            with patch.object(subprocess, "run", return_value=info):
                endpoint = ring_probe.probe_ring(3, paths, root)["NEXT"][0]
                self.assertEqual(endpoint, dict(dev="dev0", domain="0002", net_mtu=9000, active_mtu=4096))
            with patch.object(subprocess, "run", side_effect=FileNotFoundError):
                self.assertIsNone(ring_probe.probe_ring(3, paths, root)["NEXT"][0]["active_mtu"])
            self.assertIsNone(ring_probe.net_mtu(port, "192.0.2.99", root))

    def test_unavailable_rank_and_verbs_timeout(self):
        with patch.object(subprocess, "check_output", return_value="11\n12\n"):
            self.assertIn("error", ring_probe.probe_ring(0, None))
        with patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("ibv_devinfo", 2)):
            self.assertIsNone(ring_probe.active_mtu("test"))

    def test_warning_does_not_hide_missing_data(self):
        nodes = fleet("C")
        nodes[1]["ring"]["PREV"][1].update(net_mtu=1500, active_mtu=None)
        link = doctor.ring_report(nodes, [])[0]
        for key in ("peer_mtu", "rail_mtu"):
            self.assertEqual(link[key]["status"], "WARN")
            self.assertEqual({f["status"] for f in link[key]["findings"]}, {"WARN", "UNKNOWN"})

    def test_running_rank_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp).resolve()
            (proc / "exe").touch()
            cmd = proc / "cmdline"
            cmd.write_bytes(b"rank\0--rank\0" b"2\0")
            self.assertEqual(ring_probe.live_fleet(proc, 2), proc / "fleet.conf")
            cmd.write_bytes(cmd.read_bytes() + b"--fleet\0custom.conf\0")
            self.assertEqual(ring_probe.live_fleet(proc, 2), proc / "cwd/custom.conf")
            cmd.write_bytes(cmd.read_bytes().replace(b"custom.conf", b"/proc/self/fd/99"))
            self.assertEqual(ring_probe.live_fleet(proc, 2), proc / "fd/99")
            cmd.write_bytes(b"rank\0--rank\0" b"2\0--fleet\0first.conf\0--fleet\0/dev/fd/42\0")
            self.assertEqual(ring_probe.live_fleet(proc, 2), proc / "fd/42")
            cmd.write_bytes(b"rank\0--rank\0" b"2\0--fleet\0~/fleet.conf\0")
            self.assertEqual(ring_probe.live_fleet(proc, 2), Path.home() / "fleet.conf")
            with self.assertRaises(ValueError):
                ring_probe.live_fleet(proc, 3)

    def test_invalid_and_empty_fleet_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "empty.conf"
            empty.write_text("# comment only\nWEIGHTS=/tmp/foo\n")
            with self.assertRaises(ValueError):
                ring_probe.fleet_paths(empty, 0)
            probes = doctor.ring_probes(["local", "a", "b", "c"], empty)
            self.assertIn("no ring device or IP keys found", probes[0])
            missing_probes = doctor.ring_probes(["local", "a", "b", "c"], Path(tmp) / "missing.conf")
            self.assertIn("expected a regular fleet file", missing_probes[0])

    def test_shared_file_filters_other_ranks_and_unrelated_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "fleet.conf"
            config.write_text("NEXT_DEV0=one\nRANK1_NEXT_IP0=192.0.2.10\nRANK2_NEXT_IP0=192.0.2.20\n"
                              "RANK1_SSH=private-host\n")
            probes = doctor.ring_probes(["local", "a", "b", "c"], config)
            self.assertIn("192.0.2.10", probes[1])
            self.assertNotIn("192.0.2.20", probes[1])
            self.assertNotIn("private-host", probes[1])
            out = {}
            with patch.object(Path, "is_dir", return_value=False):
                exec(probes[1], {"out": out})
            self.assertEqual(out["ring"]["NEXT"], [{}, {}])
            self.assertIn("error", doctor.ring_probes(["local", "c"], config)[0])

    def test_cli_opt_in_and_exit_status(self):
        nodes = fleet("A")

        def fake_probe(host, extra):
            r = 0 if host == "local" else int(host)
            result = dict(ok=True, host=host, kernel="test", page_size=4096, memory={"MemAvailable": 8 << 30},
                          roce=[{"state": "ACTIVE"}], engine={"running": False})
            if extra:
                compile(doctor.NODE_PROBE + extra, "<remote>", "exec")
                result.update(nodes[r])
            return result

        for flags in ([], ["--check-ring"]):
            stream = io.StringIO()
            with patch.object(doctor, "parse_workers", return_value=["1", "2", "3"]), \
                    patch.object(doctor, "probe_node", side_effect=fake_probe), \
                    patch.object(sys, "argv", ["doctor", "--json"] + flags), \
                    redirect_stdout(stream), self.assertRaises(SystemExit) as exit_call:
                doctor.main()
            self.assertEqual(exit_call.exception.code, 0)
            report = json.loads(stream.getvalue())
            self.assertTrue(report["ok"])
            if flags:
                self.assertEqual(len(report["ring"]), 4)
                self.assertTrue(any("rail_mtu" in w for w in report["warnings"]))
                self.assertTrue(any("same RDMA device (NEXT0)" in w for w in report["warnings"]))
            else:
                self.assertNotIn("ring", report)
                self.assertNotIn("ring", report["nodes"][0])

    def test_print_ring_text_output(self):
        nodes = fleet("A")
        warnings = []
        links = doctor.ring_report(nodes, warnings)
        stream = io.StringIO()
        with redirect_stdout(stream):
            doctor.print_ring(links, nodes)
        out = stream.getvalue()
        self.assertIn("Switchless ring (advisory, NEXT -> PREV)", out)
        self.assertIn("0 -> 1   PASS      PASS      WARN", out)
        self.assertIn("1 -> 2   WARN      PASS      PASS", out)

    def test_probe_node_timeout_returns_error(self):
        with patch.object(doctor.subprocess, "run", side_effect=subprocess.TimeoutExpired(cmd="ssh", timeout=25)):
            res = doctor.probe_node("spark2", extra="out['ring'] = {}")
        self.assertFalse(res["ok"])
        self.assertEqual(res["target"], "spark2")
        self.assertIn("timed out", res["error"])

    def test_probe_node_clock_offset_cancels_probe_duration(self):
        # Host t0=100.0, t1=106.2 (0.1s each-way RTT + 6.0s slow remote probe), true delta=+0.25s
        payload = json.dumps({"ts": 100.35, "ts_end": 106.35})
        fake_res = subprocess.CompletedProcess(args=["ssh"], returncode=0, stdout=payload, stderr="")
        with patch.object(doctor.time, "time", side_effect=[100.0, 106.2]), \
                patch.object(doctor.subprocess, "run", return_value=fake_res):
            res = doctor.probe_node("spark2", extra="out['ring'] = {}")
        self.assertTrue(res["ok"])
        self.assertNotIn("ts_end", res)
        self.assertAlmostEqual(res["clock_offset_s"], 0.25, places=3)


if __name__ == "__main__":
    unittest.main()
