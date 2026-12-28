"""Shared test fixtures."""

from __future__ import annotations

import stat
import sys
import textwrap
from pathlib import Path

import pytest

# Behaviour switches via FAKE_XTB_MODE: ok | scf_fail_first | bad_exit | cycles_exhausted |
# hang (records its pid in FAKE_XTB_PIDFILE, then sleeps).
# cycles_exhausted mirrors real g-xTB 6.7.1 at --cycles: the failure is printed on stdout,
# but the exit code is 0 and the banner still reads "normal termination".
# With --json it writes an xtbout.json whose charges, atomic dipoles and molecular dipole are
# mutually consistent (charge spread evenly, atomic dipole 0.01 e*Bohr along z per atom).
# With --quadrupole (the g-xTB engine route) it writes the same numbers the way g-xTB does:
# a "charges" file plus the atomic dipole and quadrupole tables on stdout. Both report the
# --uhf value as the number of unpaired electrons unless FAKE_XTB_UNPAIRED overrides it.
FAKE_XTB = textwrap.dedent(
    """\
    #!{python}
    import os, sys
    from pathlib import Path

    args = sys.argv[1:]
    if args == ["--version"]:
        print("      |   xtb version 6.7.1 (fake)   |")
        sys.exit(0)
    mode = os.environ.get("FAKE_XTB_MODE", "ok")
    Path("args.log").write_text(" ".join(args))
    xyz = Path(args[0]).read_text().splitlines()
    n = int(xyz[0])
    first_scf = "--opt" in args or "--json" in args or "--quadrupole" in args
    if first_scf and mode == "scf_fail_first" and not Path("xtbrestart").exists():
        print("SCF not converged in 1000 cycles")
        sys.exit(1)
    if mode == "xtb_error":
        print("[ERROR] Program stopped due to fatal error")
        print("-2- outer")
        print("-1- fake root cause")
        sys.exit(1)
    if mode == "bad_exit":
        sys.exit(3)
    if mode == "hang":
        import time
        Path(os.environ["FAKE_XTB_PIDFILE"]).write_text(str(os.getpid()))
        time.sleep(120)
    Path("xtbrestart").write_text("restart")
    if "--opt" in args:
        out = [xyz[0], "", *xyz[2 : 2 + n]]
        Path("xtbopt.xyz").write_text("\\n".join(out) + "\\n")
        Path("xtbopt.log").write_text(
            "\\n".join(f"{{n}}\\n energy: -5.{{i}} gnorm: 0.01\\n" for i in range(4))
        )
        Path("xtbrestart").write_text("restart")
        Path(".xtboptok").write_text("")
        if mode == "cycles_exhausted":
            print("*** FAILED TO CONVERGE GEOMETRY OPTIMIZATION IN 2 ITERATIONS ***")
    if "--grad" in args:
        g = os.environ.get("FAKE_XTB_GRAD", "1e-5")
        lines = ["#", str(n), "#", "-5.0", "#"]
        lines += [g, "0.0", "0.0"] * n
        Path("in.engrad").write_text("\\n".join(lines) + "\\n")
    if "--json" in args or "--quadrupole" in args:
        import json
        bohr = 1.8897261246257702
        charge = float(args[args.index("--chrg") + 1])
        r = [[float(v) * bohr for v in ln.split()[1:4]] for ln in xyz[2 : 2 + n]]
        q = [charge / n] * n
        mu = [[0.0, 0.0, 0.01] for _ in range(n)]
        dip = [sum(q[i] * r[i][k] + mu[i][k] for i in range(n)) for k in range(3)]
        dip[2] += float(os.environ.get("FAKE_XTB_DIPOLE_ERROR", "0"))
        unpaired = float(os.environ.get(
            "FAKE_XTB_UNPAIRED", args[args.index("--uhf") + 1] if "--uhf" in args else 0))
    if "--quadrupole" in args:
        sym = [ln.split()[0] for ln in xyz[2 : 2 + n]]
        print(f"number of unpaired electrons   {{unpaired:.13E}} e")
        Path("charges").write_text("".join(f"{{v:14.8f}}\\n" for v in q))
        print("   * xtb version 6.7.1 (fake) compiled by 'nobody'")
        print("         :: total energy              -5.000000000000 Eh    ::")
        print("         :: HOMO-LUMO gap              4.200000000000 eV    ::")
        rule = "-" * 57
        print("Atomic dipole moments (in atomic units):", rule, sep="\\n")
        print("     #    Z                 x            y            z", rule, sep="\\n")
        for i in range(n):
            print(f"{{i + 1:6d}}{{0:5d}} {{sym[i]:<4s}}" + "".join(f"{{v:13.6f}}" for v in mu[i]))
        print(rule, "           total" + "".join(f"{{v:13.6f}}" for v in dip), rule, sep="\\n")
        print("         |total|     0.000000     0.000000 Debye", "", sep="\\n")
        print("Atomic quadrupole moments (in atomic units):", rule, sep="\\n")
        print("     #    Z              xx         xy         yy         xz         yz         zz")
        print(rule)
        for i in range(n):
            print(f"{{i + 1:6d}}{{0:5d}} {{sym[i]:<4s}}" + "".join(
                f"{{v:11.4f}}" for v in (0.1, 0.2, 0.3, 0.4, 0.5, -0.4)))
        print(rule, "           total" + "".join(f"{{0.0:11.4f}}" for _ in range(6)), rule, sep="\\n")
    if "--json" in args:
        Path("xtbout.json").write_text(json.dumps({{
            "total energy": -5.0,
            "HOMO-LUMO gap / eV": 4.2,
            "dipole / a.u.": dip,
            "number of unpaired electrons": unpaired,
            "partial charges": q,
            "atomic dipole moments": mu,
            "atomic quadrupole moments": [[0.1, 0.2, 0.3, 0.4, 0.5, -0.4]] * n,
            "method": "GFN2-xTB",
            "xtb version": "6.7.1 (fake)",
        }}))
    print("normal termination of xtb")
    """
)


@pytest.fixture()
def fake_xtb(tmp_path: Path) -> str:
    path = tmp_path / "fake_xtb"
    path.write_text(FAKE_XTB.format(python=sys.executable))
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)
