# CMM Transformer 存内计算研究 —— 重构与深化总体报告

> **定位**：Clean-Slate（彻底换模重开）架构重构与研究深化蓝图  
> **算力前提**：本地开发调试 + 云端租用 GPU（推荐单卡 RTX 4090 24GB 或 A100 40GB/80GB）  
> **原则**：历史 `ResNet-50 + 2L-d256` 代码与日志原样归档留底，**不背旧 checkpoint 兼容债**，但 **100% 继承**前期验证过的 CrossSim 映射经验、DAC 裁剪根因认知与 SPICE 能耗方法论。

---

## 一、为什么选择彻底重构：旧架构问题 → 新架构解法总览

结合现有仓库源码与最新实验日志（[experiment_2026-06-10_crosspath_write_noise_fix.md](file:///C:/Users/Donald/orca/workspaces/重构/CMM/log/experiment_2026-06-10_crosspath_write_noise_fix.md)、[experiment_2026-06-10_dac_range_root_cause.md](file:///C:/Users/Donald/orca/workspaces/重构/CMM/log/experiment_2026-06-10_dac_range_root_cause.md)、[experiment_2026-06-11_array_size_adc0_fix.md](file:///C:/Users/Donald/orca/workspaces/重构/CMM/log/experiment_2026-06-11_array_size_adc0_fix.md)），新架构精准对标以下 11 项核心痛点：

| 维度 | 旧架构现状与痛点 | 新架构重构解法 |
|---|---|---|
| **模型规模失真** | 2 层 `d=256` Decoder（21 个 Linear），单个 `output_proj` 占 51.7% 权重与 45.4% MAC | 升级为 **ViT Encoder + 6 层 Decoder**（`d=384` 或 `512`），`output_proj` 占比降至 < 15%，矩阵吃满 `128×128 ~ 512×512` 阵列 |
| **系统边界割裂** | ResNet-50（CNN）无法与 VMM 引擎同构，占算力大头的 Encoder 被排除在映射和能耗之外 | 更换为 **纯 Transformer（ViT + Decoder）**，Patch Embedding 等价转为 `nn.Linear`，实现 **Encoder + Decoder 全静态 VMM 同构映射** |
| **映射路径语义混淆** | [map_cmm_crosssim.py](file:///C:/Users/Donald/orca/workspaces/重构/CMM/src/map_cmm_crosssim.py) 实际直接透传 `build_crosssim_model()`，与 CrossSim-only 几乎无物理差异 | 明确定义统一 `HardwareBackend` 抽象，彻底消除“假两级映射”命名混淆；主实验锚定真实物理仿真（CrossSim），解析模型单独解耦 |
| **DAC 裁剪仅靠补丁** | [dac_adaptive_utils.py](file:///C:/Users/Donald/orca/workspaces/重构/CMM/src/dac_adaptive_utils.py) 通过 monkey-patch `module.forward` 临时绕过 `[-1,1]` 裁剪 | 将 **Input Range Calibration（Fixed / Layer-wise / Batch-wise / Percentile）** 沉淀为映射层一等公民配置 |
| **生成慢、租卡贵** | [caption_transformer.py](file:///C:/Users/Donald/orca/workspaces/重构/CMM/src/models/caption_transformer.py) 自回归解码无 KV Cache，每步重算全序列 | Decoder 原生支持 **KV Cache** + 视觉特征缓存（`decoder_only` 消融不重复跑 Encoder），大幅压缩租卡仿真时长 |
| **模型定义双轨死代码** | [decoder.py](file:///C:/Users/Donald/orca/workspaces/重构/CMM/src/models/decoder.py) 中 `TransformerDecoder` 未被使用；[train_captioner.py](file:///C:/Users/Donald/orca/workspaces/重构/CMM/src/train_captioner.py) 导入路径不统一 | 清理死代码，建立标准 Python 包结构与模型注册表（`src/models/`），全部采用统一包导入 |
| **18 个重复消融脚本** | `src/test_*_conditions.py` 大量复制粘贴，修改控制变量易漏改造成口径漂移 | 统一为 **YAML 配置驱动的通用实验引擎（Sweep Runner）**，一个入口覆盖单因素、多因素与多 seed 扫描 |
| **加载逻辑四处复制** | `load_baseline_model` / `load_crosssim_model` 在 4 个文件中重复实现 | 抽离统一的 `src/hardware/checkpoint.py` 与 `src/eval/`，唯一标准 Checkpoint 格式与自动 `synchronize` |
| **能耗脚本巨石化** | [estimate_cmm_crosssim_read_energy.py](file:///C:/Users/Donald/orca/workspaces/重构/CMM/experiments/spice/estimate_cmm_crosssim_read_energy.py) 单文件 1,464 行，职责高度耦合 | 拆分为 `conductance`、`activation_profiler`、`peripheral_model`、`spice_validator`、`ppa_model`、`sensitivity_grid` 六个高内聚模块 |
| **出图硬编码脱节** | [plot_paper_figures.py](file:///C:/Users/Donald/orca/workspaces/重构/CMM/src/plot_paper_figures.py) 中 Fig.4/6/7 仍硬编码历史常数 | **100% 数据驱动出图**：所有论文图表与 LaTeX 表格均直接读取标准实验输出 JSON/CSV |
| **缺少缓解方法与 PPA** | 只有被动退化测试，缺少模块级敏感性、算法–硬件协同缓解及面积/延迟建模 | 新增 **模块/层级敏感性画像 + 自适应 DAC / 混合精度映射 / 噪声感知微调（NAFT）+ 端到端 PPA 建模** |

---

## 二、新模型架构设计（全 Transformer 端到端方案）

### 2.1 硬件–软件计算边界（全同构设计）

```mermaid
flowchart LR
    IMG["输入图像 (224×224×3)"] --> PE["Patchify + Linear Patch Embed\n(768 -> D, 可映射至 Crossbar)"]
    PE --> POS1["+ Pos Emb (Digital)"]

    subgraph ENC["ViT Image Encoder (N_enc 层, 全同构 VMM)"]
        E_SA["Self-Attn Q/K/V/O\n[Crossbar VMM]"] --> E_D1["Score/Softmax/LN/Res\n[Digital CMOS]"]
        E_D1 --> E_FFN["FFN fc1/fc2\n[Crossbar VMM]"]
        E_FFN --> E_D2["GELU/LN/Res\n[Digital CMOS]"]
    end

    POS1 --> ENC
    ENC -->|"Visual Memory [B, 197, D]\n(支持离线/内存缓存)"| DEC

    TOK["Caption Tokens"] --> EMB["Token + Pos Emb (Digital)"]
    EMB --> DEC

    subgraph DEC["Transformer Decoder (N_dec 层, 原生 KV Cache)"]
        D_SA["Masked Self-Attn Q/K/V/O\n[Crossbar VMM]"] --> D_D1["Score/Softmax/LN/Res\n[Digital CMOS]"]
        D_D1 --> D_CA["Cross-Attn Q/K/V/O\n[Crossbar VMM]"]
        D_CA --> D_D2["Score/Softmax/LN/Res\n[Digital CMOS]"]
        D_D2 --> D_FFN["FFN fc1/fc2\n[Crossbar VMM]"]
        D_FFN --> D_D3["GELU/ReLU/LN/Res\n[Digital CMOS]"]
    end

    DEC --> HEAD["LM Head (D -> Vocab)\n[Crossbar VMM]"]
    HEAD --> OUT["Output Caption\n(Greedy / Beam Search)"]
```

### 2.2 推荐模型规格（主力模型 + 缩放对照）

在云端租用单卡（RTX 4090 24GB / A100 40GB）的条件下，提供两档推荐选型：

| 档位 | Encoder | Decoder | 总映射 Linear 数 | 映射权重规模 | `output_proj` 权重占比 | 定位与建议 |
|---|---|---|---|---|---|---|
| **推荐主力：ViT-Small + 6L Decoder** | 预训练 `vit_small_patch16_224` (`12L, d=384, 6H, ffn=1536`) | 6 层 (`d=384, 6H, ffn=1536`, Pre-LN, KV Cache) | **134 层**（Enc 73 + Dec 60 + Head 1） | ~35M（Enc ~21.7M + Dec ~10.6M + Head ~3.5M） | **~9.8%** | **性价比最高**：全同构、矩阵维度（`384×384`, `384×1536`）充分吃满 `64×64 ~ 512×512` 阵列，CrossSim 全量消融耗时可控 |
| **高配/预训练备选：ViT-Base + 6L/12L Decoder** | 预训练 `vit_base_patch16_224` / CLIP ViT-B/16 (`12L, d=768`) | 6 层 `d=512/768` 或预训练 `GPT-2-small` (`12L, d=768`) | 134 ~ 194 层 | ~110M ~ 180M | < 5%（或词表较大时独立分析） | **基线指标最高**（COCO BLEU-4 可达 0.33+ / CIDEr 1.1+），直接微调收敛极快；但全量 CrossSim 消融需重点依赖 KV Cache 与 A100 算力 |
| **同构轻量对照（可选）** | `vit_tiny_patch16_224` (`12L, d=192`) | 3 层 (`d=192`) | 104 层 | ~8M | ~20% | 仅用于论文中的 **Scaling Validation（规模缩放泛化对照）** 和本地 CPU/小卡快速开发验证 |

> [!TIP]
> **关于预训练底座（`ViT-Small + 自训 6L Decoder` vs `预训练 ViT-Base + GPT-2 微调`）**：
> - 若选用 **HuggingFace `VisionEncoderDecoder`（如 CLIP/ViT + GPT-2-small 或 DistilGPT-2 6 层）** 在 COCO 上微调，通常只需 3~5 个 epoch 就能获得极强的基线指标（CIDEr > 1.05），且 Tokenizer、KV Cache、Beam Search 生态成熟；
> - 若希望 **结构 100% 透明可控**（如灵活调整层数、Post-LN vs Pre-LN 对激活范围的影响、控制 `output_proj` 词表大小不至于 50,257 过大），则推荐 **预训练 `timm` ViT-Small + 自建干净的 6L `TransformerDecoder`（支持 KV Cache）**。

---

## 三、重构后的软件工程架构

### 3.1 新仓库目录结构

```text
CMM-v2/
├── configs/                                # 所有实验均由配置文件声明，严禁代码硬编码覆盖
│   ├── models/
│   │   ├── vit_small_dec6.yaml             # 主力模型配置
│   │   └── vit_tiny_dec3.yaml              # 轻量缩放/快速调试配置
│   ├── hardware/
│   │   ├── ideal_crosssim.yaml             # 理想基线硬件配置
│   │   ├── nominal_crosssim.yaml           # 标称非理想工作点
│   │   └── mixed_precision_policy.yaml     # 算法-硬件协同混合精度策略
│   ├── sweeps/
│   │   ├── single_factor_ablations.yaml    # 替代原 18 个 test_*_conditions.py
│   │   ├── scope_and_module_sensitivity.yaml # Encoder/Decoder & Q/K/V/O/FFN/Head 敏感性
│   │   ├── joint_nonidealities.yaml        # 多非理想因素联合扫参（含 IR drop / SAF / drift）
│   │   └── adaptive_dac_comparison.yaml    # Fixed vs Layer-wise vs Batch-wise DAC
│   └── energy/
│       ├── peripheral_literature.yaml      # 带完整出处、工艺节点、边界的文献参数库
│       └── sensitivity_grid.yaml           # ADC/DAC 单价与 bit-serial/multi-bit 敏感性网格
├── src/
│   ├── data/                               # 数据集、Tokenizer、Karpathy split / COCO val 管理
│   │   ├── coco_dataset.py
│   │   ├── tokenizer.py
│   │   └── splits.py                       # 统一固定评测图像集合（500 快速验证 / 5000 Karpathy test）
│   ├── models/                             # 纯净模型定义（与硬件映射完全解耦）
│   │   ├── vit_encoder.py                  # 支持 PatchEmbed Conv2d -> Linear 等价转换
│   │   ├── transformer_decoder.py          # 原生 KV Cache + 可选 Pre-LN/Post-LN
│   │   ├── captioner.py                    # 端到端封装 + encode_image / decode_step 接口
│   │   └── registry.py
│   ├── training/                           # 训练与硬件感知微调
│   │   ├── train_baseline.py               # 数字基线训练/微调（AMP、cosine LR、eval）
│   │   └── train_noise_aware.py            # [深化] 噪声感知微调（NAFT / QAT）
│   ├── hardware/                           # 统一硬件抽象与映射内核
│   │   ├── specs.py                        # 强类型 HardwareSpec / LayerPolicy / ScopeSelector
│   │   ├── dac_calibration.py              # 一等公民：离线 layer-wise / channel-wise 范围校准与缩放包装器
│   │   ├── backends/
│   │   │   ├── base.py                     # 统一 AnalogBackend 抽象
│   │   │   ├── crosssim_backend.py         # CrossSim 完整封装（含 IR drop / drift / nonlinear_IV / SAF）
│   │   │   └── cmm_analytical.py           # [可选] 纯 PyTorch 等效模型对照后端
│   │   ├── mapper.py                       # 统一按 Scope/Regex/Per-Layer Policy 替换 nn.Linear
│   │   └── checkpoint.py                   # 唯一标准 Checkpoint 保存/恢复与 synchronize 封装
│   ├── eval/                               # 统一评测引擎
│   │   ├── numerical.py                    # Teacher-Forcing Loss / Acc / Logit MAE / 层间特征余弦相似度
│   │   ├── caption_eval.py                 # KV-Cache 批量 Greedy / Beam 生成 + pycocoevalcap
│   │   └── aggregator.py                   # 多 seed 均值/方差汇总，输出标准 Parquet/CSV/JSON
│   ├── experiments/                        # 配置驱动实验调度器
│   │   ├── run_sweep.py                    # 通用批量扫参执行器（支持断点续跑、显存回收、manifest 生成）
│   │   ├── run_sensitivity.py              # 模块级/层级/跨模态敏感性自动扫描
│   │   └── run_diagnostics.py              # 激活分布、clipping rate、跨层误差放大诊断
│   ├── energy/                             # 模块化能耗、SPICE 与 PPA 评估套件
│   │   ├── conductance.py                  # CrossSim 电导/电阻矩阵提取
│   │   ├── activation_profiler.py          # 同时支持 Teacher-Forcing 与 Autoregressive 多步真实激活统计
│   │   ├── peripheral_model.py             # 5 项外围分解 + 文献元数据 + kT/C 下界校验 + 边界表导出
│   │   ├── spice_validator.py              # ngspice 网表生成与 high/median/low tile 瞬态闭环校验
│   │   ├── ppa_model.py                    # [深化] Tile 面积、ADC/DAC 面积与流水线/串行延迟建模
│   │   └── run_energy_analysis.py          # 能耗与敏感性网格统一入口
│   └── viz/                                # 纯数据驱动论文出图与制表
│       ├── style.py                        # 统一期刊风格（IEEE/ACM 双栏尺寸、色盲友好配色）
│       ├── plot_ablations.py               # 自动读取 sweep JSON 生成所有退化曲线与对比图
│       ├── plot_sensitivity.py             # 层级 × 模块级敏感性热力图 & 跨模态误差传播图
│       ├── plot_energy_ppa.py              # 能耗分解、文献敏感性热力图、SPICE 误差图、PPA Pareto 图
│       └── export_latex_tables.py          # 直接从 JSON/CSV 导出论文 LaTeX 表格，杜绝手抄错误
├── tests/                                  # 单元测试与等价性回归测试
│   ├── test_kv_cache_equivalence.py        # 验证带 KV Cache 解码与全序列前向严格等价
│   ├── test_patch_embed_equivalence.py     # 验证 Conv2d PatchEmbed 与 Linear 等价
│   ├── test_hardware_mapping_ideal.py      # 理想映射 MAE < 1e-5 回归测试
│   └── test_energy_accounting.py           # 防止重复计入 E_core 或静默回退单价为 0
└── runs/                                   # 所有实验产物按 run_id 规范隔离（config + checkpoints + metrics + plots）
```

### 3.2 核心设计原则（避免重蹈旧架构覆辙）

1. **配置即实验真相（Single Source of Truth）**：每次运行自动把完整解析后的 YAML 配置、Git commit、随机种子与评测子集 ID 写入 `runs/<exp_id>/config_resolved.yaml` 与 `manifest.json`，彻底杜绝“忘记某个脚本硬覆盖了 ADC=10 还是 ADC=0”。
2. **Per-Layer Policy 原生支持**：`mapper.py` 不再要求所有层共用同一组硬件参数，而是支持按层名/模块组下发不同策略（例如：`encoder.*` 与 `decoder.*`、`self_attn` 与 `ffn`、或第 0 层单独高精度），直接支撑**模块敏感性实验**与**混合精度协同设计**。
3. **Adaptive DAC 与量化解耦**：在 `dac_calibration.py` 中明确区分两套正交概念：
   - **数值精度侧**：`dac_bits` + `range_mode`（`fixed`, `layer_wise_absmax`, `layer_wise_percentile`, `batch_wise`）；
   - **物理能耗侧**：`dac_unit_energy_pj`（固定物理满量程 $V_{\text{read}}$，与激活缩放系数解耦），彻底消除 [energy_analysis_plan.md](file:///C:/Users/Donald/orca/workspaces/重构/CMM/docs/energy_analysis_plan.md) 中指出的语义歧义。
4. **不保存海量冗余大 Checkpoint**：对于纯推理态的非理想性扫参（如 ADC/DAC/read noise/tile size），除需要做 SPICE 电导提取的少量代表工作点外，**默认支持“内存内即时映射 + 评测 + 释放”模式**（`--no-save-weights`），只保存 `manifest.json`、预测结果与指标，大幅节省云端磁盘和 IO 时间！

---

## 四、研究深化路线图（5 大核心科研支柱）

为了使重构后的工作不仅工程规范，更具备**强创新点与顶会/主流期刊竞争力**，建议围绕以下 5 条研究支柱展开：

```mermaid
flowchart TD
    P1["支柱 1: 端到端全 Transformer 映射\n(Encoder-only vs Decoder-only vs Full)"] --> P2["支柱 2: 模块级与深度级敏感性画像\n(Q/K/V/O vs FFN vs LM Head; 浅层 vs 深层)"]
    P2 --> P3["支柱 3: 高级物理非理想性与联合工作点\n(IR Drop / SAF / Drift / Nonlinear I-V + 联合退化)"]
    P2 --> P4["支柱 4: 算法-硬件协同缓解设计\n(Layer-wise Adaptive DAC + 敏感度驱动混合精度 + NAFT)"]
    P3 --> P4
    P4 --> P5["支柱 5: 可审计的端到端能耗 & PPA 闭环\n(自回归真实能耗 + ngspice 校验 + 文献敏感性 + 面积/延迟 Pareto)"]
```

1. **支柱 1：端到端全 Transformer 与跨模态误差传播**
   - 对比 `encoder_only`、`decoder_only`、`full_transformer` 三档映射范围；
   - 量化视觉特征的模拟误差如何通过 Cross-Attention 传播并放大到文本生成，填补此前“Encoder 排除在外”的最大系统缺口。
2. **支柱 2：精细化模块级 & 深度级敏感性剖析**
   - 分别仅对单一模块组（`self_attn.q/k/v/o`、`cross_attn.q/k/v/o`、`ffn.fc1/fc2`、`output_proj`）和单一深度（Layer 0 ~ Layer L-1）施加噪声/量化，绘制 **2D 敏感度热力图**；
   - 结合激活分布分析（Pre-LN vs Post-LN），给出物理可解释的归因（为什么某些层/模块对 DAC clipping 或写噪声更脆弱）。
3. **支柱 3：更真实的硬件非理想性 + 联合工作点**
   - 在 CrossSim 后端启用并系统评估之前未覆盖的器件/阵列级非理想效应：**寄生线阻与 IR Drop**、**Stuck-at-Fault (SAF)**、**电导漂移（Drift）**、**Ron/Roff 分布失配**；
   - 构建 **多因素联合工作点**（同时开启 write noise + read noise + cell_bits + ADC + DAC + tile size），寻找真实硬件约束下的可行工作区间。
4. **支柱 4：算法–硬件协同设计（论文核心方法贡献）**
   - **轻量级自适应输入范围（Layer-wise Adaptive DAC）**：离线校准每层缩放因子，用极低数字开销彻底消除固定 `[-1,1]` clipping 崩溃；
   - **敏感度驱动的混合精度/异构阵列分配**：根据支柱 2 的敏感度画像，对高敏感层保留较高 ADC/DAC/cell bit 或冗余映射，对低敏感层激进降 bit，在保持精度几乎无损（ΔBLEU-4 < 0.5%）下大幅削减外围 ADC/DAC 能耗与面积；
   - **噪声感知微调（NAFT / QAT）**：在云端 GPU 上对解码器/全网进行数个 epoch 的硬件噪声注入微调，显著拉高整网对高写噪声（1e-2）和低 bit（4-bit）的鲁棒性下限。
5. **支柱 5：透明、可审计的端到端能耗与 PPA 评估**
   - 严格落实 [energy_analysis_plan.md](file:///C:/Users/Donald/orca/workspaces/重构/CMM/docs/energy_analysis_plan.md) 的方法论规范：区分物理计算的 `E_core`（ngspice 校验 < 1e-4 相对误差）与文献标定的外围能耗，输出完整的 **Included/Excluded 边界表** 与 **$e_{\text{ADC}} \times e_{\text{DAC}}$ 敏感性热力图**；
   - 扩展 **自回归多步解码能耗**（不再局限于 teacher-forcing 单次前向）以及 **面积（Tile + ADC/DAC）与延迟（Latency）** 估算，展示协同设计前后的 **Accuracy–Energy–Area Pareto 前沿**。

---

## 五、租卡算力规划与分阶段实施计划

为了把租用云端 GPU 的费用压到最低、把研发效率拉到最高，建议严格执行 **“本地写完测通 → 租卡集中跑数 → 本地出图写作”** 的 5 阶段节奏：

| 阶段 | 运行环境 | 核心交付物 | 验收标准（Gate） |
|---|---|---|---|
| **Phase 0：脚手架与核心验证** | 本地机器（免费） | 新目录结构、`models/`（含 ViT + KV-Cache Decoder）、`hardware/`、`tests/` | 全部单元测试通过：KV Cache 误差 < 1e-6；PatchEmbed Linear 等价；理想 CrossSim 映射 Logit MAE < 1e-5 |
| **Phase 1：新基线模型训练** | 租卡（4090 / A100） | 在 COCO 2014 上训练/微调新主力模型（及可选轻量对照），保存干净基线 checkpoint | Karpathy test / val 集达到强基线（目标 BLEU-4 ≥ 0.30，CIDEr ≥ 1.00），推理速度与显存达标 |
| **Phase 2：统一基线消融与模块剖析** | 租卡 | 跑通支柱 1 & 2（全套单因素扫参 + Scope 对比 + 模块/层级敏感度热力图 + DAC 分布诊断） | 所有 sweep 使用同一控制条件与随机种子；`eval` 与 `viz` 脚本零手工干预产出完整图表 |
| **Phase 3：高级非理想性与协同缓解** | 租卡 | 跑通支柱 3 & 4（IR Drop/SAF/Drift + 联合工作点 + Adaptive DAC + 混合精度策略 + NAFT 微调） | 相比无缓解的标称非理想基线，在相同硬件约束下取得显著精度恢复或在同精度下显著降低外围开销 |
| **Phase 4：端到端 SPICE/能耗与 PPA 闭环** | 租卡（短时采样）+ 本地 | 跑通支柱 5（全模型自回归激活采样、ngspice 校验、文献敏感性热力图、面积/延迟 Pareto、LaTeX 制表） | ngspice 校验相对误差 < 1e-4；所有论文图表与表格 100% 自动溯源生成 |

### 租卡省钱的 4 条关键工程实践
1. **先做 KV Cache 再跑大规模评估**：Decoder 6 层无 KV Cache 时生成 30 token 要做 $1+2+\dots+30=465$ 次前向；加 KV Cache 后降至 $30$ 次单 token 前向，CrossSim 仿真提速 **5~10 倍**。
2. **缓存视觉特征**：在跑 `decoder_only` 消融时，先把评测集图像的 ViT Encoder 视觉 memory 一次性算完缓存在内存/磁盘中，后续几十组 Decoder 扫参直接跳过 Encoder。
3. **两阶段评测规模**：调参/探索阶段用固定 `500` 图子集快速验证；最终论文主表与核心图统一跑 `1000` 图或标准 **Karpathy test split（5,000 图）**。
4. **内存内扫参 + 断点续跑**：仅保存基线与少量代表工作点的完整权重，绝大多数消融点直接“映射 → 评测 → 写指标 JSON → 释放显存”，避免云盘爆满与无效序列化耗时。

---

## 六、待确认的关键设计决策（拍板后即可进入 Phase 0 实施）

在动手建新代码库前，请确认以下 4 个关键选项：

1. **新主力模型路线**：
   - **选项 A（推荐）**：`timm` 预训练 **ViT-Small (`d=384, 12L`) + 自建 6 层 Transformer Decoder (`d=384`)** —— 架构完全透明可控，CrossSim 仿真速度与科研说服力最均衡；
   - **选项 B**：基于 HuggingFace 预训练 **ViT-Base + DistilGPT-2 (6L) / GPT-2 (12L)** 在 COCO 上微调 —— 基线指标最高、训练最快，但模型更重、词表更大（50k），CrossSim 仿真开销更高。
2. **代码存放方式**：
   - 在当前工作区新建独立项目目录（如 `CMM_v2/`），将现有 `CMM/` 原样保留作为历史归档；还是直接在 `CMM/` 内开新 Git 分支重构？
3. **是否保留纯 PyTorch `CMMLinear` 后端**：
   - 仅以 CrossSim 物理仿真作为主引擎（聚焦 Transformer-CIM 架构与协同优化），还是仍需保留一个干净解耦的 `cmm_analytical` 后端用来对比“解析近似 vs 真实器件仿真”的误差？
4. **目标发表定位（可选补充）**：
   - 偏向 **电路/EDA/体系结构方向**（如 IEEE TCAD / TVLSI / DAC / DATE / ACM JETC，更重硬件非理想性、混合精度映射、SPICE 与 PPA），还是偏向 **AI/多媒体系统方向**（更重任务指标与端到端生成质量）？这会影响我们在支柱 3/4/5 中的实验权重分配。
