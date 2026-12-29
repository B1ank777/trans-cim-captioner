# trans-cim-captioner

> Hardware-Friendly Full-Transformer Image Captioning on Memristor Crossbar Arrays (CrossSim) with End-to-End 45nm Energy/PPA Modeling and Zynq UltraScale+ (`XCZU5EV`) FPGA Co-Design Interface

## Overview

`trans-cim-captioner` is a clean-slate research framework investigating hardware non-idealities, algorithm–hardware co-design mitigations, and end-to-end energy/PPA of a **100% homogeneous Transformer** image captioning model mapped onto memristor crossbar arrays.

### Key Architectural Properties

- **Full-Transformer Homogeneous Mapping (134 Linear Layers)**:
  - **Encoder**: Pretrained `ViT-Small` (`12L, d_model=384, 6 heads, ffn_dim=1536`, Pre-LN, GELU) with `PatchEmbed` losslessly reparameterized to `nn.Linear(768, 384)` and unfused `q/k/v/o` projections (**73 Linear layers**).
  - **Decoder**: Custom 6-layer Hardware-Friendly Transformer Decoder (`6L, d_model=384, 6 heads, ffn_dim=1536`, Pre-LN, **ReLU**, native **KV Cache**) + `output_proj` (**61 Linear layers**).
  - **100% `64/128` Crossbar Tile Utilization**: Every mapped dimension (`768, 384, 1536, 8192`) is an exact multiple of `64` and `128`, eliminating tile padding waste.
  - **Multiplier-Free Scaling**: `head_dim = 64` gives $1/\sqrt{d_k} = 1/8 = 2^{-3}$ (exact `>> 3` shift in Verilog), and `power2_layer_wise` Adaptive DAC uses $2^k$ per-layer bit-shifts.
- **Two Clean Simulation Paths**: Pure **Digital Baseline** vs **CrossSim Physical Simulation** (`Generic` controlled sweeps + measured `RRAMWan` Nature 2022 + `RRAMMilo` IRPS 2021 with nonlinear I-V + wire-resistance IR Drop `Rp_row/Rp_col`).
- **End-to-End 45nm Energy & PPA Modeling**: Covers all 4 system energy buckets (`Crossbar Core` with ngspice validation + `Analog Peripherals` + `Digital Non-VMM Ops` with `rtl_measured` override slot + `45nm SRAM / KV Cache`) under real autoregressive decoding.
- **ALINX AXU5EVB-P (`XCZU5EV`) FPGA Handoff**: Built-in fixed-point digital peripheral emulation (`INT16` datapath, `INT8` weights & KV Cache fitting within 640 KB BRAM) and Verilog `$readmemh` `.hex` Golden Vector export.

## Repository Layout

- `docs/`: [refactor_report.md](docs/refactor_report.md), [executable_plan.md](docs/executable_plan.md)
- `configs/`: YAML configurations for models, hardware specs, ablation sweeps, and 45nm energy references
- `src/trans_cim/`: Core package (`data/`, `models/`, `training/`, `hardware/`, `eval/`, `experiments/`, `energy/`, `viz/`)
- `tests/`: Equivalence, accounting, and FPGA Golden Vector unit tests
- `rtl/`: Reserved for Phase 5 Verilog RTL targeting ALINX AXU5EVB-P (`XCZU5EV-2SFVC784I`)

## Quick Start (Phase 0 Local Verification)

```bash
pip install -e ".[dev]"
pytest
```
