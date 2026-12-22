# Qwen2.5-3B 电商客服 V3

在项目根目录激活训练环境，安装支持 CUDA 的 PyTorch、transformers、peft 和 accelerate。基座目录为 `model/Qwen/Qwen2___5-3B-Instruct`，缺少基座时先运行 `python demo_02_download_qwen_model.py`。

## 数据规模与训练目标

| 数据集 | 单轮 | 多轮 | 合计 |
| --- | ---: | ---: | ---: |
| [训练集](../data/ecommerce_customer_service_sft_1500_v3.json) | 1010 | 490 | 1500 |
| [验证集](../data/ecommerce_validation_150_v3.json) | 95 | 55 | 150 |

每条样本的 `messages` 从统一的系统提示开始，随后按顺序保留用户问题和客服回答。训练时只对客服回答和结束符计算损失。`category`、`subcategory`、`difficulty` 和 `source` 分别记录业务分类、细分场景、难度和来源，供筛选和统计使用。

| 业务场景 | 训练 | 验证 | 复测重点 |
| --- | ---: | ---: | --- |
| 商品咨询 | 250 | 25 | 规格未注明防水等级时，能否说明无法确认游泳适用性 |
| 订单咨询 | 250 | 25 | 能否按付款时间计算发货期限，并区分实际发货进度 |
| 优惠活动 | 250 | 25 | 满足门槛后，能否继续核对叠加规则 |
| 物流配送 | 200 | 20 | 包裹已到站时，能否避免保证当天送达 |
| 售后服务 | 200 | 20 | 能否区分申请审核、退款成功和资金到账 |
| 投诉处理 | 200 | 20 | 能否回应具体困扰，避免承诺赔偿金额 |
| 客服协助 | 150 | 15 | 能否说明操作权限，引导用户通过合适的渠道处理 |

V3 根据语境自然问候。遇到故障、等待或投诉时，先回应具体困扰，再给出处理步骤。用户补充信息后直接承接，避免重复寒暄。

## 数据质量审查

[逐条初审](v3_audit.csv) 记录原集合、原序号、初审原因、新集合、新序号及修改前后的末轮回答。[业务分布](v3_distribution.csv) 可按子类查看多轮数量。以下标签来自调整前的 1650 条样本，仅供筛查，不参与训练，也不代表人工验收结果。

| 初审标签 | 数量 | 判定依据 |
| --- | ---: | --- |
| 需要修改 | 905 | 续轮重复问候，或选中处理的高频固定表达 |
| 优秀 | 34 | 未触发上述规则，且绝对时间复算正确、末轮正文唯一 |
| 可用 | 711 | 其余未触发修改规则的样本 |
| 建议删除 | 0 | 未发现完整用户输入完全重复的样本 |

本次调整了 545 条多轮样本的重复问候和 360 条单轮样本的固定表达。其中 151 条多轮样本还补充了业务处理步骤。81 条针对尚未提交申请的情况给出具体操作，70 条针对审核中的情况说明超时后如何核实进度。推理程序已取消强制补问候语。

本次复算的 270 条绝对时间样本均通过。承诺类关键词命中的 13 条回复均在说明无法保证送达或到账时间。其他业务规则、近义重复和跨轮矛盾仍需人工抽查。调整前的数据、推理模块和文档备份在项目根目录的 `.archive_previous/v3_before_audit.zip`。

### 验证集划分

将每条对话全部用户输入拼接，归一化数字、空白和部分标点后按组划分。训练和验证各交换 47 条，同组跨集的验证样本从 45 条降到 0 条。近义问题和答案模板仍可能相似。比较模型时请从相同基座重训，避免旧模型见过新验证题。

## 检查与训练

第一条命令检查数据编码。本次检查读取了 1500 条训练样本和 150 条验证样本，训练集最长序列为 300 tokens。第二条命令开始训练。重复训练前请备份 `output_v3/ecommerce_customer_service_lora`。已有适配器可直接推理，但要评估本次数据调整的效果，需要使用调整后数据训练出的适配器。

```powershell
python train_qwen2.5_ecommerce_lora_v3.py --check
python train_qwen2.5_ecommerce_lora_v3.py --epochs 3 --lr 5e-5
```

## 推理与批量测试

输入 exit 结束交互后运行测试。18 道题各用独立会话，查看 output_v3/test_results_lora.md 核对参考答案。使用 --model both 可同时评测基座。

```powershell
python infer_qwen2.5_ecommerce_lora_v3.py
python test_ecommerce_model_v3.py --model lora
```

使用 NF4 时需安装 bitsandbytes，将训练和推理脚本中的 lora_v3 换为 lora_nf4_v3，测试追加 --nf4。输出目录为 output_qlora_v3。

### GPU 环境（24GB 显存）

检测到 CUDA GPU 时自动使用 GPU：3B 模型以 BF16 加载（约 6GB），`batch_size=4`、梯度累积 2（有效批次仍为 8），显存 ≥16GB 时关闭梯度检查点，验证 batch 设为 8，注意力使用 SDPA，按序列长度分组采样减少 padding 浪费，并默认尝试开启 torch.compile（需要 torch≥2.1、triton 和 gcc，不满足自动跳过；`--no-compile` 可关闭）。24GB 显存下普通 LoRA（`lora_v3`）即可，无需 NF4。如需调整可用 `--batch-size`、`--grad-accum`、`--grad-checkpointing on|off`。

### 魔搭 CPU 工作区（32GB 内存 / 8 核 CPU）

没有 GPU 时脚本会自动回退到 CPU 训练：基座以 float32 加载（约 12GB 内存），关闭混合精度和 DataLoader 锁页内存，并使用全部 CPU 线程。首次运行且本地缺少基座时，会通过 `modelscope` 自动下载 `Qwen/Qwen2.5-3B-Instruct` 到 `./model/Qwen/Qwen2.5-3B-Instruct`。CPU 环境只能使用普通 LoRA（`lora_v3`），NF4 需要 CUDA GPU。

```bash
pip install torch transformers peft accelerate modelscope
python train_qwen2.5_ecommerce_lora_v3.py --check
python train_qwen2.5_ecommerce_lora_v3.py --epochs 3 --lr 5e-5
python test_ecommerce_model_v3.py --model lora --max_new_tokens 256
```

CPU 训练默认会自动选择最优配置，也可手动控制：

| 参数 | 默认行为 | 说明 |
| --- | --- | --- |
| `--cpu-dtype auto\|fp32\|bf16` | auto | 检测到 AVX512-BF16/AMX 时用 bf16（约 6GB 内存、提速约 1.5–4 倍），否则 fp32 |
| `--grad-checkpointing auto\|on\|off` | CPU 关闭 | CPU 32GB 内存足够，关闭省下约 30% 时间；GPU 仍默认开启 |
| `--compile` | 关闭 | 启用 torch.compile 进一步加速，需 gcc 首次编译 |

如果启用 bf16 后出现算子或精度报错（例如旧版 transformers 在 CPU 上不支持 BF16 混合精度），追加 `--cpu-dtype fp32` 即可回退。

训练中断后用 `--resume` 从 `output_v3/ecommerce_customer_service_lora` 下最新的 checkpoint 继续；想减少中断损失可加 `--save-steps 50` 每 50 步保存一次。

```bash
python train_qwen2.5_ecommerce_lora_v3.py --epochs 3 --lr 5e-5 --cpu-dtype bf16
```

注意：3B 模型在 8 核 CPU 上训练很慢，建议先用 `--epochs 1` 或少量样本确认流程和耗时，再决定训练轮数。

单轮和多轮测试用例、逐轮判定标准及评分表见 [V3 手工测试文档](v3_manual_tests.md)。

