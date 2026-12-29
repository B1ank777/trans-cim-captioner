# Phase 5 Verilog RTL Workspace — ALINX AXU5EVB-P (`XCZU5EV-2SFVC784I`)

This directory is reserved for Phase 5 Verilog RTL modules implementing the digital peripheral & control subsystem of the hybrid CIM-FPGA prototype.

## Target Board Hardware Envelope (`XCZU5EV-2SFVC784I`)

- **PS**: Quad-core ARM Cortex-A53 + 4 GB DDR4 (MIPI camera capture, 224×224 preprocessing, 8,192-word display lookup)
- **PL**: 117,120 LUTs | 234,240 FFs | 1,248 DSP48E2 (18×25) | **5.1 Mb BRAM (~640 KB, NO URAM)** | 1 GB PL DDR4

## Planned Verilog Modules & Python Golden Vector Contract

All modules verify bit-for-bit against `.hex` files exported by `trans_cim.hardware.fpga_export.export_golden_vectors`:

1. `adaptive_shift_unit.v`: Power-of-2 (`>> shift_k` / `<< shift_k`) INT16 saturating shifter (zero DSP multipliers)
2. `psum_accum_unit.v`: Cross-tile partial-sum accumulator + digital bias add (`INT16`)
3. `layernorm_int16.v`, `softmax_int16.v`, `gelu_lut_int16.v`: Digital non-VMM peripheral units
4. `kv_cache_bram_ctrl.v`: Ping-pong BRAM manager (6L self-attn KV = 138 KB resident + 1L cross-attn visual KV = 151 KB ping-pong, staying safely under 640 KB BRAM)
5. `xbar_surrogate_mac_array.v`: Parameterizable INT8×INT16 DSP48E2 behavioral crossbar surrogate array

Once synthesized in Vivado, measured peripheral power feeds back into `configs/energy/tech_45nm_reference.yaml` (`rtl_measured_overrides_j_per_image`).
