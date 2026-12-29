# `trans-cim-captioner` 重构与深化完整可执行计划

> **状态**：需求与架构设计树全部对齐（Q1–Q13 已锁定，零隐含假设）  
> **新仓库目录**：`C:\Users\Donald\orca\workspaces\重构\trans-cim-captioner`（新建独立 GitHub 仓库；原 [CMM](file:///C:/Users/Donald/orca/workspaces/重构/CMM) 仓库原样归档不修改）  
> **目标硬件**：云端训练/仿真按 **单卡 RTX 4090 (24GB)** 优化；后续硬件原型目标板卡为 **ALINX AXU5EVB-P（`XCZU5EV-2SFVC784I` + MIPI 摄像头套餐）**

---

## 一、已锁定核心决策总表（Decision Lock: Q1–Q13）

| 编号 | 决策项 | 锁定结论 |
|---|---|---|
| **Q1** | Verilog/FPGA 定位 | **混合 CIM-FPGA 原型**：CrossSim 负责忆阻器 Crossbar 物理仿真；FPGA PL 侧用 Verilog 实现数字外围与控制通路（移位式 Adaptive DAC、Partial-Sum 累加、LayerNorm、Softmax、KV Cache 调度 + Crossbar 定点 MAC 行为替身） |
| **Q2** | 仿真后端路径 | **仅保留两路**：纯净数字基线（Digital Baseline）vs CrossSim 物理仿真；**彻底移除旧 PyTorch `CMMLinear` 近似层** |
| **Q3** | 非理想性与缓解主线 | 三层递进：① 全模型 Scope + 单因素 + 层×模块敏感性画像；② 寄生线阻 IR Drop + 实测 RRAM 模型 + 联合工作点；③ **2 的幂次 Layer-wise Adaptive DAC** + **敏感度驱动混合精度** + **轻量噪声感知微调（NAFT）** |
| **Q4** | 训练与数据集策略 | `timm` 预训练 `ViT-Small` + 自建 6 层 KV-Cache Decoder；两阶段训练（先冻结 Encoder 训 Decoder，再低 LR 联合微调）；标准 COCO 2014 **Karpathy split** |
| **Q5** | 仓库与算力规格 | 新建独立仓库 `trans-cim-captioner`；按单卡 **RTX 4090 (24GB)** 调优，同时本地 CPU 可跑全部单元测试与 1-batch 烟雾测试 |
| **Q6** | 硬件友好算子与接口 | Encoder 保留预训练 `ViT-Small`（Pre-LN + GELU，`PatchEmbed` 转 `Linear`）；Decoder 采用 **Pre-LN + ReLU**；全网维度 100% 整除 `64/128`；注意力缩放 `1/sqrt(64) = 2^-3`（精确右移 3 位）；内置 Golden Vector 导出接口 |
| **Q7** | 词表规格 | COCO Word-level 词表，按词频截断并精确对齐 **`vocab_size = 8,192`（`64 × 128`）**（13-bit 定长 token ID，`output_proj` 满载 `128×128` Tile） |
| **Q8** | 整网能耗与 PPA 口径 | **4 块全模型端到端能耗**（Crossbar Core + 模拟外围 + 数字非 VMM + SRAM/KV Cache），统一锚定 **45nm CMOS**，配套同口径全数字端到端基线，并预留 `rtl_measured` 实测功耗回填接口 |
| **Q9** | CrossSim 物理器件 | 双层验证：`Generic` 参数化器件做严格受控单变量扫描；**`RRAMWan`（Nature 2022 NeuRRAM）** + **`RRAMMilo`（IRPS 2021，含三阶非线性 I-V）** + **寄生线阻 IR Drop** 做真实联合工作点验证 |
| **Q10** | 阶段边界 | Phase 0–4 交付完整 Python/CrossSim/能耗/论文图表与 Golden Vector 导出器；Phase 5 独立衔接 AXU5EVB-P Verilog RTL 实现与上板验证 |
| **Q11** | `XCZU5EV` 定点契约 | 数字外围计算通路 **INT16**（适配 DSP48E2 18×25），Crossbar 行为替身权重与 DDR4/KV Cache 存储 **INT8**（严格控制在 640 KB BRAM 安全线内），导出 `.npy` + Verilog `$readmemh` `.hex` |
| **Q12** | 评测规模与解码 | 消融/敏感性扫参固定 **500 图**（Karpathy val 固定子集）+ Greedy（KV Cache）；论文最终主表跑 **1,000 图**（4090 实测耗时充裕时一键扩至 **5,000 图完整 Karpathy test**），关键点补 **Beam=3** 对照 |
| **Q13** | 启动方式 | 先确认本可执行计划，确认后即刻初始化本地 `trans-cim-captioner` 仓库并进入 Phase 0 |

---

## 二、全同构模型架构与硬件资源预算

### 2.1 模型结构与 `64/128` Crossbar Tile 完美对齐

整网共 **134 个可映射静态 `nn.Linear` 层**，无任何 CNN 异构算子：

| 模块 | 层数 / 子层 | 权重矩阵维度 `[out, in]` | `128×128` Tile 拓扑 | 阵列利用率 | 参数量 |
|---|---|---|---|---|---|
| **ViT PatchEmbed**（`Conv2d -> Linear` 等价转换） | 1 | `[384, 768]` | `3 × 6 = 18` | **100%** | 0.29 M |
| **ViT Encoder**（`vit_small_patch16_224`, 12L, 6H, Pre-LN, GELU） | 12 × (`q,k,v,o` + `fc1,fc2`) = **72** | `[384,384]` / `[1536,384]` / `[384,1536]` | `3×3` / `12×3` / `3×12` | **100%** | 21.23 M |
| **Transformer Decoder**（自建 6L, 6H, Pre-LN, ReLU, KV Cache） | 6 × (Self `q,k,v,o` + Cross `q,k,v,o` + FFN `fc1,fc2`) = **60** | `[384,384]` / `[1536,384]` / `[384,1536]` | `3×3` / `12×3` / `3×12` | **100%** | 14.16 M |
| **LM Head (`output_proj`)** | 1 | `[8192, 384]` | `64 × 3 = 192` | **100%** | 3.15 M |
| **总计（静态 VMM）** | **134 个 Linear** | 全部为 `64` 和 `128` 的整数倍 | — | **100%（零填充浪费）** | **38.83 M** |

- **`output_proj` 占比**：从旧版 2L-d256 的 **51.7%** 降至 **8.1%**，Transformer Block（Encoder + Decoder）成为绝对主体。
- **注意力缩放零乘法器**：`d_model = 384`, `num_heads = 6` ⇒ `head_dim = 64` ⇒ $\frac{1}{\sqrt{d_k}} = \frac{1}{8} = 2^{-3}$（Verilog 精确右移 3 位 `>> 3`）。
- **KV Cache 加速**：Decoder 原生支持 `past_key_values`（Self-Attn 增量追加、Cross-Attn 视觉 K/V 仅首步计算一次并全程复用），将 30 步自回归推理的 Decoder VMM 计算量压缩 **~5–10×**。

### 2.2 `ALINX AXU5EVB-P (XCZU5EV)` 资源映射与 BRAM 安全校验

针对 `XCZU5EV-2SFVC784I`（**117,120 LUT / 1,248 DSP48E2 / 5.1 Mb = 640 KB BRAM / 无 URAM / 4GB PS DDR4 + 1GB PL DDR4 + MIPI 摄像头**）：

| 存储/计算对象 | 位宽 | 容量 / 算力需求 | AXU5EVB-P 落点 | 安全余量 |
|---|---|---|---|---|
| 整网静态权重（38.83M） | INT8 | ~38.8 MB | **PL DDR4 (1 GB)** / PS DDR4 流式 AXI-DMA | 极充裕 |
| Decoder 6 层 Self-Attn KV Cache（`max_len=30`） | INT8 | `6 × 2 × 30 × 384 × 1B = 138.2 KB` | **PL 片上 BRAM**（常驻） | 占用 21.6% BRAM |
| 单层 Cross-Attn 视觉 KV Cache（197 token） | INT8 | `2 × 197 × 384 × 1B = 151.3 KB` | **PL 片上 BRAM 乒乓缓冲**（6 层完整 908 KB 存 DDR4 按层预取） | 占用 23.6% BRAM |
| 当前层激活 + Partial-Sum 累加缓存 | INT16 | ~96–160 KB | **PL 片上 BRAM** | 合计 BRAM < 70%（< 450 KB / 640 KB） |
| 数字外围 + Crossbar 替身 MAC 阵列 | INT16 / INT8 | ~256–512 DSP48E2 | **PL DSP48E2 (1,248 个)** | < 45% DSP |
| MIPI 采集 + 224×224 预处理 + 8,192 词表显示 | FP32 / CPU | 轻量控制 | **PS 4 核 ARM Cortex-A53 + 4GB DDR4** | 极充裕 |

---

## 三、新仓库工程架构与核心契约

### 3.1 目录结构

```text
trans-cim-captioner/
├── README.md
├── pyproject.toml / requirements.txt
├── configs/
│   ├── models/
│   │   └── vit_small_dec6.yaml                 # 主力模型配置（134 Linear, 8192 vocab）
│   ├── hardware/
│   │   ├── digital_baseline.yaml               # 纯净数字基线
│   │   ├── crosssim_ideal.yaml                 # CrossSim 理想基线（无噪声、理想 ADC/DAC）
│   │   ├── crosssim_nominal.yaml               # Generic 标称非理想工作点
│   │   ├── rram_wan_nature2022.yaml            # 实测 RRAMWan (Rmin>=25.5kΩ)
│   │   ├── rram_milo_irps2021.yaml             # 实测 RRAMMilo (G in [50,225]uS, 含非线性 I-V)
│   │   └── codesign_mixed_precision.yaml       # 移位式 Adaptive DAC + 敏感度混合精度策略
│   ├── sweeps/
│   │   ├── single_factor_ablations.yaml        # 统一单因素扫参（ADC/DAC/cell_bits/write/read/tile/IR_drop）
│   │   ├── scope_ablation.yaml                 # encoder_only / decoder_only / full_transformer
│   │   ├── module_layer_sensitivity.yaml       # 逐层 × 逐模块组敏感性扫描
│   │   ├── dac_range_ablation.yaml             # fixed vs power2_layer_wise vs absmax_layer_wise vs batch_wise
│   │   └── joint_nonidealities.yaml            # RRAMWan / RRAMMilo + IR Drop + ADC/DAC 联合工作点
│   └── energy/
│       ├── tech_45nm_reference.yaml            # 统一 45nm CMOS 参数库（含完整文献出处与边界）
│       └── sensitivity_grid.yaml               # e_ADC × e_DAC 与 multi-bit vs bit-serial 网格
├── src/trans_cim/
│   ├── __init__.py
│   ├── data/
│   │   ├── karpathy_splits.py                  # Karpathy split 解析 + 固定 500/1000/5000 图像 ID 列表
│   │   ├── vocab.py                            # 精确对齐 8,192 词表（<pad>,<bos>,<eos>,<unk> + 8188 高频词）
│   │   └── dataset.py                          # COCO Dataset、Image Transform 与 DataLoader
│   ├── models/
│   │   ├── vit_encoder.py                      # timm ViT-Small 封装 + PatchEmbed Conv2d->Linear 精确转换
│   │   ├── decoder.py                          # 6L Pre-LN ReLU TransformerDecoder（原生 KV Cache + >>3 缩放）
│   │   ├── captioner.py                        # ViTCaptioner（支持 encode_images 缓存与增量 decode_step）
│   │   └── factory.py                          # 配置驱动模型工厂
│   ├── training/
│   │   ├── train_baseline.py                   # 两阶段训练（Stage1 冻 Encoder -> Stage2 联合微调，AMP + Cosine LR）
│   │   └── train_naft.py                       # 轻量噪声感知微调（NAFT：前向注入受控写/量化噪声 + STE）
│   ├── hardware/
│   │   ├── specs.py                            # 强类型 HardwareSpec / LayerPolicy / ScopeSelector（支持正则匹配）
│   │   ├── dac_scaling.py                      # 一等公民：Fixed / Absmax / Power-of-2 (2^k) Layer-wise DAC 校准与封装
│   │   ├── crosssim_mapper.py                  # CrossSim AnalogLinear 映射（支持逐层异构精度/噪声/IR Drop/实测器件）
│   │   ├── checkpoint.py                       # 唯一标准 Checkpoint 读写器（schema_version="transcim_v1"，自动 synchronize）
│   │   └── fpga_export.py                      # XCZU5EV 定点模拟与 Golden Vector 导出器（INT16/INT8 + .hex/.npy + shift_k）
│   ├── eval/
│   │   ├── numerical.py                        # Teacher-Forcing Loss / Acc / Logit MAE / 跨模态特征余弦相似度
│   │   ├── caption_eval.py                     # KV-Cache 批量 Greedy / Beam=3 生成 + pycocoevalcap 评测
│   │   └── stats.py                            # 多 seed 均值/标准差聚合与配对显著性汇总
│   ├── experiments/
│   │   ├── run_sweep.py                        # 统一配置驱动扫参引擎（支持内存内即时评测、断点续跑、视觉特征缓存）
│   │   ├── run_sensitivity.py                  # 2D 层 × 模块敏感性引擎
│   │   └── run_diagnostics.py                  # 逐层激活分布、clip_rate、跨层误差传播诊断
│   ├── energy/
│   │   ├── conductance.py                      # CrossSim BALANCED 正负阵列物理电导/电阻提取
│   │   ├── autoregressive_profiler.py          # 真实自回归全序列 Hook 统计（同时记录 VMM 激活、数字 OPs、SRAM/KV 字节）
│   │   ├── digital_ops_45nm.py                 # 45nm 数字非 VMM 算子（LN/Softmax/Dynamic Attn/ReLU/GELU/Emb）+ 全数字基线 + rtl_measured 回填
│   │   ├── sram_cacti_45nm.py                  # 45nm SRAM / KV Cache 读写能耗与面积模型
│   │   ├── peripheral_model.py                 # ADC/DAC/Accum/Bias/Adaptive-Shift 5+1 项参数化外围模型 + kT/C 校验
│   │   ├── spice_validator.py                  # High/Median/Low 代表 Tile 的 ngspice 瞬态闭环校验（误差 < 1e-4）
│   │   ├── ppa_model.py                        # 45nm Tile 面积、ADC/DAC 面积、流水线/串行延迟与 Pareto 分析
│   │   └── run_energy_ppa.py                   # 端到端整网能耗与敏感性网格统一入口
│   └── viz/
│       ├── style.py                            # IEEE/ACM 双栏统一视觉规范
│       ├── plot_all.py                         # 100% 数据驱动出图（零硬编码常数）
│       └── export_latex.py                     # 自动从标准结果 JSON/CSV 导出论文 LaTeX 表格
├── tests/
│   ├── test_patch_embed_equivalence.py         # Conv2d vs Linear PatchEmbed MAE < 1e-6
│   ├── test_kv_cache_equivalence.py            # KV Cache 增量解码 vs 全序列前向 Logit MAE < 1e-5
│   ├── test_crosssim_ideal_equivalence.py      # 理想 CrossSim 映射 vs Digital Logit MAE < 1e-5
│   ├── test_power2_adaptive_dac.py             # 2^k 移位缩放数值正确性（含数字 bias 不被错误缩放）
│   ├── test_energy_accounting.py               # 边界校验、防 E_core 重复计入、防单价静默回退 0
│   └── test_fpga_golden_export.py              # INT16/INT8 量化与 .hex 文件格式自检
├── rtl/                                        # [Phase 5 预留] AXU5EVB-P Verilog 源码与 Testbench
└── runs/                                       # 所有运行产物按 exp_id 隔离（config_resolved.yaml + manifest + metrics + plots）
```

### 3.2 关键防坑设计契约

1. **配置即真相**：每个实验目录保存 `config_resolved.yaml`（含 Git SHA、随机种子、固定图像 ID 列表哈希、CrossSim 版本），绝不允许代码内部静默硬覆盖 CLI/YAML 参数。
2. **明确分离 DAC 数值精度与物理能耗**：
   - `dac_bits` + `dac_range_mode`（`fixed` / `power2_layer_wise` / `absmax_layer_wise` / `batch_wise`）仅控制 CrossSim 输入数值量化；
   - `dac_unit_energy_pj` 仅控制物理外围能耗（固定物理 $V_{\text{read}}$），彻底杜绝 `dac_bits=0` 与 `dac_energy > 0` 的语义混淆。
3. **内存内扫参模式（`save_mapped_weights: false`）**：除了需要做 SPICE 电导提取的少量代表点（如 Nominal、RRAMWan、RRAMMilo、Mixed-Precision）保存 `.pt` 外，几十个常规消融点全部在内存中即时映射、评测、写 JSON 后释放，极大节省云端磁盘和 IO。
4. **单变量消融统一控制基线**：所有单因素扫描严格共享同一控制条件（`tile=128×128, cell_bits=0, adc=0, dac=0, write=0, read=0, Rp=0`，或明确标注的带噪基准），避免历史版 ADC=10 混入 array size 的事故重演。

---

## 四、核心实验矩阵（论文完整证据链）

| 组别 | 实验内容 | 评测口径 | 预期产出图/表 |
|---|---|---|---|
| **E0：数字基线与理想映射校验** | Digital Baseline（Greedy + Beam=3）vs CrossSim Ideal（`full_transformer` 134 层） | 500 / 1,000（或 5,000）Karpathy test | 表 1：模型架构与零损等价性验证（MAE $<10^{-5}$） |
| **E1：全模型映射范围（Scope）消融** | `encoder_only`（73 层）vs `decoder_only`（61 层）vs `full_transformer`（134 层）在噪声/量化下的对比 + 跨模态特征余弦相似度 | 500 图 | 图 1：跨模态误差传播与三档 Scope 退化曲线 |
| **E2：统一控制单因素消融** | 扫描 `ADC (4~12b)`、`DAC (4~12b, fixed vs power2)`、`cell_bits (2~8b, cont.)`、`write_noise (0~1e-2, 3 seeds)`、`read_noise (0~1e-2, 3 seeds)`、`tile_size (64~512)`、`IR drop (Rp=0~5Ω)` | 500 图（噪声 3 seeds） | 图 2–4：全套单因素退化曲线（含误差棒） |
| **E3：2D 层 × 模块敏感性画像** | 逐层（Enc L0–L11, Dec L0–L5）× 逐模块组（`patch_embed`, `self_attn.q/k/v/o`, `cross_attn.q/k/v/o`, `ffn.fc1/fc2`, `output_proj`）施加标准扰动与激活分布统计 | 500 图 | 图 5：**18 层 × 模块 敏感性热力图** + 激活范围分布 |
| **E4：实测 RRAM 器件与联合工作点** | `RRAMWan`（Nature 2022）与 `RRAMMilo`（IRPS 2021，开非线性 I-V）+ 线阻 IR Drop + 标称 ADC/DAC 联合注入 | 1,000（或 5,000）图，3 seeds | 表 2：真实物理器件端到端退化基线 |
| **E5：硬件友好协同缓解消融** | 逐步叠加：① 原始固定 DAC → ② **2 的幂次 Layer-wise Adaptive DAC** → ③ **敏感度驱动混合精度 ADC/DAC** → ④ **轻量 NAFT 微调**（覆盖 `Generic` + `RRAMWan` + `RRAMMilo`） | 1,000（或 5,000）图 + Beam=3 | 表 3 & 图 6：消融增益表 + 精度恢复对比 |
| **E6：45nm 整网端到端能耗 & PPA** | 真实自回归逐图能耗分解（`E_core + E_periph + E_digital_non_VMM + E_sram_kv`）vs 同口径 45nm 全数字基线；ngspice High/Median/Low 校验；$e_{\text{ADC}} \times e_{\text{DAC}}$ 敏感性网格；混合精度前后 **Accuracy–Energy–Area Pareto** | 200–500 图真实自回归采样 | 表 4（含 Included/Excluded 边界表）+ 图 7–9（分解柱图、SPICE 校验图、敏感性热力图、PPA Pareto 图） |
| **E7：FPGA 定点一致性验证** | 导出单图完整推理的 INT16 数字外围 + INT8 权重/KV Cache Golden Vectors（`.hex`/`.npy`），验证定点数字外围精度损失（目标 $\Delta\text{BLEU-4} < 0.002$） | 500 图定点评测 + 5 图完整 `.hex` 导出 | 表 5：`XCZU5EV` 定点误差与资源映射预算表 |

---

## 五、分阶段实施里程碑与租卡执行手册

### Phase 0：新仓库搭建与本地零成本全验证（本地运行，0 租卡费）
- **交付内容**：
  1. 初始化 `C:\Users\Donald\orca\workspaces\重构\trans-cim-captioner`（`git init`，配置 `.gitignore`、`pyproject.toml`、`README.md`）。
  2. 实现 `src/trans_cim/models/`（`ViT-Small` + `PatchEmbed` Linear 化 + 6 层 Pre-LN ReLU KV-Cache Decoder）。
  3. 实现 `src/trans_cim/hardware/`（`HardwareSpec`、`crosssim_mapper`、`dac_scaling`（含 `power2`）、`checkpoint`、`fpga_export`）。
  4. 实现 `src/trans_cim/experiments/run_sweep.py`、`src/trans_cim/eval/`、`src/trans_cim/energy/` 骨架与全套 6 个 `tests/` 单元测试。
- **验收 Gate 0**：本地 CPU 跑通 `pytest` 全部绿灯（PatchEmbed MAE $<10^{-6}$、KV Cache 等价 MAE $<10^{-5}$、理想 CrossSim 等价 MAE $<10^{-5}$、Energy 防重复计入校验通过、`.hex` Golden Vector 导出自检通过），推送至 GitHub 新仓库。

### Phase 1：云端租卡基线训练（单卡 RTX 4090 24GB，预计 4–8 小时）
- **交付内容**：
  1. 在云端挂载/下载 COCO 2014 + Karpathy split JSON，生成精确 `8,192` 词表并锁定固定 `500 / 1000 / 5000` 评测 ID 文件。
  2. 两阶段训练 `vit_small_dec6`：
     - Stage 1（冻结 ViT-Small，训 6L Decoder，~10 epochs，`lr=3e-4` Cosine + Warmup + AMP）；
     - Stage 2（解冻 ViT 顶层或全网微调，~5–8 epochs，Encoder `lr=1e-5` / Decoder `lr=5e-5`）。
  3. 跑完 Digital Baseline 评测（500 / 1,000 / 5,000 图，Greedy + Beam=3）并同步回传基线 checkpoint（~150 MB）与 `vocab_8192.json`。
- **验收 Gate 1**：COCO Karpathy test 基线达标（目标 **BLEU-4 ≥ 0.30，CIDEr ≥ 1.00**），且 CrossSim Ideal 映射（134 层全映）在 500 图上指标与 Digital 完全一致。

### Phase 2：基础消融、Scope 对比与 2D 敏感性画像（单卡 RTX 4090，预计 8–12 小时）
- **交付内容**：
  1. 运行 `E1`（`encoder_only` / `decoder_only` / `full_transformer`）、`E2`（全套统一控制单因素扫参，含 IR Drop）、`E3`（18 层 × 模块 2D 敏感性矩阵 + 激活分布与 clipping 诊断）。
  2. `decoder_only` 扫参自动开启**视觉特征缓存**；所有扫参默认 `save_mapped_weights=false`。
- **验收 Gate 2**：完整产出 `runs/e1..e3/` 下的标准 `manifest.json` 与 `metrics.json`，敏感性热力图清晰区分高敏感层与低敏感层，可直接指导 Phase 3 混合精度策略。

### Phase 3：实测 RRAM 联合工作点与协同缓解（单卡 RTX 4090，预计 6–10 小时）
- **交付内容**：
  1. 运行 `E4`（`RRAMWan` + `RRAMMilo` + IR Drop + 标称 ADC/DAC 联合退化）。
  2. 离线校准 `power2_layer_wise` Adaptive DAC 缩放因子表 `shift_k`；基于 Phase 2 敏感性热力图生成 `codesign_mixed_precision.yaml`（高敏感层保高精度，低敏感层降 bit）。
  3. 运行 `train_naft.py`（3–5 epochs 轻量噪声感知微调）并完成 `E5` 消融主表（1,000 / 5,000 图 + Beam=3），保存 4 个代表性映射模型用于 Phase 4 能耗分析。
- **验收 Gate 3**：在 `RRAMWan` / `RRAMMilo` + 联合非理想条件下，协同缓解方案实现显著精度恢复（接近 Digital Baseline），同时显著降低平均 ADC/DAC 位宽需求。

### Phase 4：45nm 整网端到端能耗、ngspice 校验、PPA 与自动出图（短时租卡采样 + 本地完成）
- **交付内容**：
  1. 在 4 个代表性工作点（Digital Reference、CrossSim Nominal、RRAMWan/Milo 未缓解、协同混合精度缓解后）上运行 `run_energy_ppa.py`，采集真实自回归全序列激活、数字 OPs 与 SRAM/KV Cache 字节数。
  2. 本地跑 ngspice 瞬态校验（High/Median/Low 代表 Tile，相对误差 $<10^{-4}$）、$e_{\text{ADC}} \times e_{\text{DAC}}$ 敏感性热力图、45nm Area/Latency Pareto 计算。
  3. 运行 `E7` 导出面向 `XCZU5EV` 的定点 Golden Vectors（`.hex`/`.npy`），验证 INT16/INT8 定点外围精度损失。
  4. 运行 `src/trans_cim/viz/plot_all.py` 与 `export_latex.py`，一键生成全部论文 PNG/PDF 图表与 LaTeX 表格。
- **验收 Gate 4**：所有论文数字 100% 源自 `runs/` 下的原始 JSON/CSV，零手工抄写；Included/Excluded 边界表与 45nm 文献出处完整闭环。

### Phase 5（后续硬件阶段）：ALINX AXU5EVB-P Verilog 上板与功耗回填
- **交付内容**：
  1. 在 `rtl/` 中按模块化顺序编写 Verilog：
     - `adaptive_shift_unit.v`（2 的幂次移位器 + INT16 饱和截断）
     - `psum_accum_unit.v`（跨 Tile Partial-Sum 累加与数字 Bias）
     - `layernorm_int16.v` & `softmax_int16.v` & `gelu_lut_int16.v`
     - `kv_cache_bram_ctrl.v`（适配 640 KB BRAM 乒乓缓冲 + AXI-DMA 权重/KV 流）
     - `xbar_surrogate_mac_array.v`（INT8×INT16 DSP48E2 行为替身阵列）
  2. 使用 Phase 4 导出的 `.hex` Golden Vectors 跑 Verilog Testbench 逐拍 100% 比特精确对齐。
  3. Vivado 综合实现（目标器件 `xczu5ev-sfvc784-2-i`），提取真实 LUT/FF/DSP/BRAM 利用率、时序与功耗报告，将实测数字外围功耗通过 `source: "rtl_measured"` 回填至 Phase 4 能耗框架。
  4. 联调 PS 端 ARM Linux + MIPI 摄像头采集 + PL 端硬件推理，跑通实机端到端图像描述 Demo。

---

## 六、准备就绪确认

如果本计划完全符合你的预期，回复 **“确认执行”**（或指出任何希望微调的条款），我将立刻开始 **Phase 0**：
1. 在 `C:\Users\Donald\orca\workspaces\重构\trans-cim-captioner` 初始化全新仓库与规范目录结构；
2. 编写核心模型（`ViT-Small` PatchEmbed Linear 化 + 6 层 Pre-LN ReLU KV-Cache Decoder）、统一硬件映射引擎（CrossSim + 2 的幂次 Adaptive DAC + `XCZU5EV` Golden Vector 导出器）以及全套回归单元测试并在本地跑通验证。
