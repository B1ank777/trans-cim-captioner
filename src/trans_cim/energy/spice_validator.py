from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Dict, Optional

import numpy as np


def analytic_tile_energy(
    resistance_ohm: np.ndarray,
    row_voltages: np.ndarray,
    pulse_ns: float,
) -> Dict[str, float]:
    """Ideal virtual-ground analytical core read energy: E = sum_i(V_i^2 * sum_j(G_ij)) * t_pulse.

    `resistance_ohm` has shape `[in_rows, out_cols]` aligned with `row_voltages` `[in_rows]`.
    """
    r = np.asarray(resistance_ohm, dtype=np.float64)
    v = np.asarray(row_voltages, dtype=np.float64)
    if r.ndim != 2 or r.shape[0] != v.shape[0]:
        raise ValueError(f"Shape mismatch: resistance {r.shape} vs voltages {v.shape}")
    g = 1.0 / np.maximum(r, 1e-30)
    row_g = g.sum(axis=1)
    power_w = float(np.sum((v * v) * row_g))
    current_a = float(np.sum(np.abs(v) * row_g))
    energy_j = power_w * float(pulse_ns) * 1e-9
    return {"power_w": power_w, "energy_j": energy_j, "read_current_a": current_a}


def write_tile_netlist(
    resistance_ohm: np.ndarray,
    row_voltages: np.ndarray,
    pulse_ns: float,
    netlist_path: Path,
    dat_path: Path,
    *,
    pulse_rise_ns: float = 0.001,
    pulse_fall_ns: float = 0.001,
    tran_step_ns: Optional[float] = None,
) -> Dict[str, float]:
    """Generate an ngspice transient netlist collapsing virtual-ground columns per row."""
    r = np.asarray(resistance_ohm, dtype=np.float64)
    v = np.asarray(row_voltages, dtype=np.float64)
    rows, cols = r.shape
    step_ns = max(float(pulse_ns) / 200.0, 0.01) if tran_step_ns is None else float(tran_step_ns)
    stop_ns = float(pulse_ns) + float(pulse_rise_ns) + float(pulse_fall_ns)
    period_ns = max(stop_ns * 2.0, float(pulse_ns) * 3.0)

    netlist_path.parent.mkdir(parents=True, exist_ok=True)
    dat_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "* trans-cim-captioner ideal virtual-ground crossbar core validation",
        f"* rows={rows} cols={cols} pulse_ns={pulse_ns}",
    ]
    power_terms = []
    for i in range(rows):
        lines.append(
            f"Vrow{i} row{i} 0 PULSE(0 {float(v[i]):.12g} 0 {pulse_rise_ns:.12g}n {pulse_fall_ns:.12g}n {pulse_ns:.12g}n {period_ns:.12g}n)"
        )
        row_g = float(np.sum(1.0 / np.maximum(r[i, :], 1e-30)))
        req = 1.0 / max(row_g, 1e-30)
        lines.append(f"Req{i} row{i} 0 {req:.12g}")
        power_terms.append(f"(v(row{i})*v(row{i})/{req:.12g})")

    expr = " + ".join(power_terms) if power_terms else "0"
    lines.extend(
        [
            f".tran {step_ns:.12g}n {stop_ns:.12g}n",
            ".control",
            "set wr_vecnames",
            "set wr_singlescale",
            "run",
            f"let p_tot = {expr}",
            f"wrdata {dat_path.as_posix()} p_tot",
            "quit",
            ".endc",
            ".end",
        ]
    )
    netlist_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"tran_step_ns": step_ns, "stop_ns": stop_ns}


def integrate_ngspice_power_dat(dat_path: Path) -> float:
    """Trapezoidal integration of ngspice wrdata (time_s, power_w) file."""
    times = []
    powers = []
    for raw_line in dat_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 2:
            continue
        try:
            t, p = float(parts[0]), float(parts[1])
        except ValueError:
            continue
        times.append(t)
        powers.append(p)
    if len(times) < 2:
        raise RuntimeError(f"Insufficient waveform points in {dat_path}")
    return float(np.trapezoid(np.asarray(powers), np.asarray(times)))


def run_ngspice_tile_validation(
    resistance_ohm: np.ndarray,
    row_voltages: np.ndarray,
    pulse_ns: float,
    work_dir: Path,
    tag: str,
    ngspice_bin: str = "ngspice",
) -> Dict[str, float]:
    """Run ngspice transient simulation and compare against analytical core read energy."""
    analytic = analytic_tile_energy(resistance_ohm, row_voltages, pulse_ns)
    netlist = work_dir / f"{tag}.cir"
    dat = work_dir / f"{tag}.dat"
    meta = write_tile_netlist(resistance_ohm, row_voltages, pulse_ns, netlist, dat)
    subprocess.run([ngspice_bin, "-b", str(netlist)], check=True, capture_output=True, text=True)
    spice_e = integrate_ngspice_power_dat(dat)
    rel_err = abs(spice_e - analytic["energy_j"]) / max(abs(analytic["energy_j"]), 1e-30)
    return {
        "analytic_energy_j": analytic["energy_j"],
        "spice_energy_j": spice_e,
        "relative_error": rel_err,
        **meta,
    }
