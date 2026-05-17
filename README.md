# SMD-LLM: 基于 LLM 的 SMD 时序异常检测

把 SMD（Server Machine Dataset，38 维多变量时序）的滑窗经 **PatchTST 特征提取 → Projector 投影到 LLM embedding 空间 → Qwen2.5-7B-Instruct (LoRA) → 分类头** 做二分类异常检测。设计思路参考 [BearLLM](https://github.com/SIA-IDE/BearLLM)。

## 端到端数据流

```
原始 SMD .txt (T×38)
    │  preprocess.py: 标准化 + 写 npy
    ▼
SMDDataset (滑窗)
    │
    ▼
PatchTSTEncoder         channel-independent, (B,W,C) -> (B,C,N,d_model)
    │
    ▼
Projector               通道池化 + Linear 投到 LLM hidden, (B,N,llm_hidden)
    │
    ▼
Qwen2.5-7B-Instruct (frozen) + LoRA
    │  把 soft tokens 插到 prompt 的 <TS> 位置, 取最后 hidden 末位
    ▼
ClassificationHead      (B, 2) logits
```

## 目录结构

```
NewNewNew/
├── configs/                    YAML 配置
├── src/
│   ├── data/                   预处理 + Dataset + Normalizer
│   ├── models/                 PatchTST / Projector / LLMWrapper / Head / AnomalyModel
│   ├── training/               Trainer + Loss
│   ├── evaluation/             metrics + point-adjust
│   └── utils/                  config / logger / seed
├── scripts/                    入口脚本
│   ├── preprocess_smd.py
│   ├── download_qwen.py
│   ├── pretrain_extractor.py   (stub, Phase A)
│   ├── train.py
│   └── evaluate.py
├── checkpoints/, logs/, pretrained/    gitignored
├── requirements.txt
└── .env.example
```

## 环境

服务器: Linux + 2×RTX 3090, CUDA 12+。

```bash
conda create -n smdllm python=3.10 -y
conda activate smdllm
pip install -r requirements.txt
cp .env.example .env   # 填好 HF_TOKEN 等
```

## 数据

原始 SMD 放在 `/home/nick/projects/new/data/SMD/`，结构:

```
SMD/
├── train/machine-*-*.txt
├── test/machine-*-*.txt
└── test_label/machine-*-*.txt
```

预处理:

```bash
python scripts/preprocess_smd.py
```

会生成 `SMD/processed/machine-*-*/{train,test,test_label}.npy` 和 `stats.json`。

## 拉 Qwen2.5-7B-Instruct

```bash
python scripts/download_qwen.py
```

默认拉到 `./pretrained/Qwen2.5-7B-Instruct/`。HF 失败会自动尝试 ModelScope。

## 训练

```bash
accelerate config                                  # 第一次跑前选 2-GPU + bf16
accelerate launch scripts/train.py
# 覆盖任意配置:
accelerate launch scripts/train.py train.batch_size=4 train.lr_llm=5e-5
```

## 评估

```bash
python scripts/evaluate.py
```

会输出 binary F1/precision/recall/AUROC/AUPRC 以及 point-adjust 版本。

## 设计要点

- **特征提取**: PatchTST channel-independent，每通道单独 patch + 共享 Transformer encoder
- **Soft tokens**: PatchTST 输出按通道池化后线性投影到 LLM hidden_size，作为伪 token 插入 prompt 的 `<TS>` 占位处
- **LLM 训练**: 冻结 Qwen 主干，叠 LoRA (`q,k,v,o_proj`)，bf16 + gradient checkpointing
- **分类**: 取最后一层 hidden 的最后一个位置过 MLP → (B, 2)
- **训练**: 两组 learning rate（特征侧 / LoRA 侧）

## 后续轮次 TODO

- Phase A: PatchTST masked-reconstruction self-supervised 预训练
- 单元测试 (pytest)
- W&B 接入
- ckpt resume / EMA
- 推理服务化

## 参考

- BearLLM: <https://github.com/SIA-IDE/BearLLM>
- PatchTST: Nie et al., *A Time Series is Worth 64 Words*, ICLR 2023
- Point-adjust 评估: Su et al., *Robust Anomaly Detection for Multivariate Time Series through Stochastic Recurrent Neural Network*, KDD 2019
