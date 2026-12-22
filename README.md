# tokenizer_sl

使用自训练 300K tokenizer 在 nanoGPT 上预训练 50M transformer（含词嵌入时共约 204M 参数）。模型上下文为 4096，学习率为 2e-2。

## 环境

项目使用 conda，验证环境为 `fineweb50m`，Python 3.11.18。训练使用 PyTorch 2.9.1、bf16 和 `torch.compile`。

```bash
conda create -n fineweb50m python=3.11 -y
conda activate fineweb50m
python -m pip install -r requirements.txt
```

GPU 运行需要兼容的 NVIDIA 驱动和 CUDA 版 PyTorch。容器内验证使用 H100、`torch 2.9.1+cu128`。

## 直接训练仓库中的 50 步样例

`data/fineweb_edu/first_50_steps/rank*.npz` 保存了四个 rank 在实际训练前 50 步中采样的全部 batch。单卡会串行回放这四个 rank 的全部 batch，四卡则一一对应 rank 文件。

```bash
# 四卡，与原训练的全局 batch 一致
GPUS=3,4,5,6 TRAIN_MODE=first50 bash train_fineweb_50m.sh start

# 空闲卡较少时，也可用一张卡串行回放完整全局 batch
GPUS=0 TRAIN_MODE=first50 bash train_fineweb_50m.sh start

# 查看样例训练日志与状态
TRAIN_MODE=first50 bash train_fineweb_50m.sh status
```

此时实际执行 50 次更新（iter 0–49），每步全局 128 条序列、524,288 tokens。学习率 warmup 与 cosine 日程保持原 19,209-iter 配置。

样例模式只评估 `val` 集；每次 eval 单独保存 checkpoint，并额外保留指向最新 checkpoint 的 `ckpt.pt` 硬链接。逐步 loss、grad_norm 和 lr 写入 `train_metrics.jsonl`，同时记录到离线 WandB。输出默认位于 `out-fineweb-50m-first50`。单卡与四卡的梯度归约顺序不同，数值可能存在小幅差异。

## 使用完整数据训练

按你的要求，仓库只包含 50 步训练样例，没有上传完整的约 10.07B-token `train.bin`。完整预训练需要使用已有的完整数据目录，或由 `prepare.py` 重新生成。

在容器中使用已准备的完整数据：

```bash
DATA_DIR=/home/zhangyinyan/pretraining/nanoGPT/data/fineweb_edu \
GPUS=3,4,5,6 bash train_fineweb_50m.sh start
```

由原始 Parquet 重新生成数据，输出目录应在项目外：

```bash
python data/fineweb_edu/prepare.py \
  --input-root /path/to/fineweb-edu/data \
  --output-dir /path/to/fineweb_full
```

tokenizer 默认从仓库内的 `tokenizers/o200k-split-300k/tokenizer.json` 加载。数据处理保留完整文档，末尾不截断；确定性文件排序和文档打乱使用 seed `20261212`。生成完成后：

```bash
DATA_DIR=/path/to/fineweb_full bash train_fineweb_50m.sh start
```

完整训练配置为 `config/train_fineweb_50m_300k_lr2e-2.py`，每 1011 iter 做一次 eval，共 20 次评估；每个评估点均保留独立 checkpoint。

## 其他

- `bench.py` 是上游性能基准脚本，默认读取原生 OpenWebText；可用 `--real_data=False` 测试不含数据集的小规模模型。
- `full_dataset_manifest.json`、`full_dataset_verified.json` 和 `verified.json` 保存原始完整数据的统计和校验证据；`manifest.json` 专门描述前 50 步样例的结构、索引、seed 与 SHA256。
- `TRAIN_MODE=first50 bash train_fineweb_50m.sh stop` 停止样例训练；普通模式的停止命令相同，但不带 `TRAIN_MODE`。
- `REQUIRE_FREE_GPUS=1` 可让启动脚本在目标 GPU 已有显存占用时拒绝启动。
