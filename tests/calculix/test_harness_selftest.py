#!/usr/bin/env python3
"""Self-tests for the harness itself (no ccx needed): the pieces whose failure
would turn a broken material into a green run."""
import importlib.util
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("run_harness", HERE.parent / "run_harness.py")
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)

DECK = ("*MATERIAL, NAME=@A_NCG_UMAT\n*USER MATERIAL, CONSTANTS=2\n1.3, 0.7\n"
        "*SOLID SECTION, ELSET=E, MATERIAL=@A_NCG_UMAT\n")


def fake_ccx(directory: Path, body: str) -> str:
    path = directory / "fake_ccx"
    path.write_text("#!/bin/sh\n" + body + "\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


class OverrideConstants(unittest.TestCase):
    def test_replaces_values(self):
        out = h.override_constants(DECK, [1.31, 0.7])
        self.assertIn("1.31, 0.7\n", out)
        self.assertIn("*SOLID SECTION", out)

    def test_count_mismatch_is_an_error(self):
        with self.assertRaises(ValueError):
            h.override_constants(DECK, [1.0])

    def test_missing_block_is_an_error(self):
        with self.assertRaises(ValueError):
            h.override_constants("*NODE\n1,0,0,0\n", [1.0, 2.0])


class CcxRun(unittest.TestCase):
    def test_stale_job_dat_cannot_pass(self):
        # A ccx that exits 0 and writes nothing must not inherit the previous
        # case's job.dat.
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "job.dat").write_text("stale result\n")
            ccx = fake_ccx(work, "exit 0")
            err = h.ccx_run(ccx, work, "*NODE\n", None)
            self.assertEqual(err, "ccx wrote no job.dat")

    def test_nonzero_exit_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            err = h.ccx_run(fake_ccx(work, "echo boom; exit 255"), work, "x\n", None)
            self.assertIn("ccx exit 255", err)

    def test_star_error_with_exit_zero_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            ccx = fake_ccx(work, "echo ' *ERROR in x'; echo 1 > job.dat")
            self.assertIn("*ERROR", h.ccx_run(ccx, work, "x\n", None))


class CompareDat(unittest.TestCase):
    def run_compare(self, gold: str, test: str, *extra: str):
        with tempfile.TemporaryDirectory() as tmp:
            g, t = Path(tmp) / "g.dat", Path(tmp) / "t.dat"
            g.write_text(gold)
            t.write_text(test)
            return subprocess.run(
                [sys.executable, "-I", str(HERE / "compare_dat.py"), str(g), str(t), *extra],
                capture_output=True, text=True)

    ROW = " 1 1 {} 0.0\n"

    def test_equal_passes(self):
        r = self.run_compare(self.ROW.format("2.7E-02"), self.ROW.format("2.7E-02"))
        self.assertEqual(r.returncode, 0, r.stdout)

    def test_mismatch_fails(self):
        r = self.run_compare(self.ROW.format("2.7E-02"), self.ROW.format("2.71E-02"))
        self.assertEqual(r.returncode, 1)
        self.assertIn("RESULT: FAIL", r.stdout)

    def test_nan_in_test_fails(self):
        r = self.run_compare(self.ROW.format("2.7E-02"), self.ROW.format("NaN"))
        self.assertEqual(r.returncode, 1, r.stdout)

    def test_fortran_exponent_without_e_is_parsed(self):
        r = self.run_compare(self.ROW.format("6.071532-319"), self.ROW.format("6.071532E-319"))
        self.assertEqual(r.returncode, 0, r.stdout)

    def test_field_count_mismatch_fails(self):
        r = self.run_compare(self.ROW * 2, self.ROW)
        self.assertEqual(r.returncode, 1)


if __name__ == "__main__":
    unittest.main()
