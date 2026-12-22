import argparse
import importlib.util
import os
import shutil
from pathlib import Path
# 在导入 torch 之前设置线程数，确保 MKL/OpenMP 按全部 CPU 核心初始化。
_cpu = os.cpu_count() or 8
os.environ.setdefault("OMP_NUM_THREADS", str(_cpu))
os.environ.setdefault("MKL_NUM_THREADS", str(_cpu))
import torch
from torch.utils.data import Sampler
from transformers import Trainer as HfTrainer, TrainingArguments, set_seed
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from ecommerce_v3 import adapter, base, cpu_bf16_supported, tokenizer
from prepare_ecommerce_v3 import DATA, VALID, read
from inspect import signature


class LengthGroupedSampler(Sampler):
    """
    按序列长度分组采样，减少动态 padding 浪费。
    对长度加少量随机扰动后排序，分成与 batch 等大的组再打乱组顺序，
    既让同一批内样本长度接近，又保持每个 epoch 的随机性。
    """
    def __init__(self, lengths, batch_size, seed=42):
        self.lengths = list(lengths)
        self.batch_size = max(1, batch_size)
        self.seed = seed

    def __len__(self):
        return len(self.lengths)

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed)
        jitter = torch.rand(len(self.lengths), generator=g).tolist()
        keys = [length + j * 32 for length, j in zip(self.lengths, jitter)]
        order = sorted(range(len(keys)), key=keys.__getitem__)
        batches = [order[i:i + self.batch_size]
                   for i in range(0, len(order), self.batch_size)]
        for i in torch.randperm(len(batches), generator=g).tolist():
            yield from batches[i]


class Trainer(HfTrainer):
    """在标准 Trainer 上用长度分组采样替换默认随机采样。"""
    def __init__(self, *args, lengths=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._lengths = lengths

    def _get_train_sampler(self, *args, **kwargs):
        if self._lengths is not None:
            epoch = int(getattr(self.state, "epoch", 0) or 0)
            return LengthGroupedSampler(
                self._lengths, self.args.per_device_train_batch_size,
                self.args.seed + epoch,
            )
        return super()._get_train_sampler(*args, **kwargs)


def encode(tok, row):
    """
    将一条多轮客服对话转换为模型训练所需的编码格式。
    训练目标：
    1. 将完整对话编码为 input_ids，作为模型输入。
    2. 将非 assistant 角色对应的 labels 设置为 -100，不参与损失计算。
    3. 仅对 assistant 的回复内容计算损失，让模型学习客服回复方式。
    4. 对每轮 assistant 回复追加 EOS 结束标记。

    通过这种方式，模型可以利用完整的历史对话作为上下文，
    但只学习客服角色的回复内容。
    """
    messages = row["messages"]
    # 使用模型自身的 Chat Template 将多轮对话转换为 Token ID。
    # tokenize=True 表示直接返回 Token ID 列表。
    ids = tok.apply_chat_template(messages, tokenize=True)
    # 限制训练序列长度，避免超出模型上下文窗口。
    # 同时确保最后一条消息来自 assistant，保证存在训练目标。
    if len(ids) > 1024 or messages[-1]["role"] != "assistant":
        raise ValueError("请检查长度或最后一轮角色：" + row["subcategory"])
    # 初始化标签数组，全部设置为 -100。
    # 在 PyTorch 的交叉熵损失计算中，-100 表示忽略该位置。
    # 因此，system 和 user 消息虽然作为模型输入，但不参与损失计算。
    labels = [-100] * len(ids)
    # 遍历对话中的每一条消息，只处理 assistant 的回复。
    # 这样可以让模型学习多轮对话中每一轮客服的回答。
    for i, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        # 获取当前 assistant 回复之前的完整对话前缀。
        # add_generation_prompt=True 会在末尾添加 assistant 的角色标记，
        # 因此 prefix 的长度就是当前回复正文开始的位置。
        prefix = tok.apply_chat_template(messages[:i], add_generation_prompt=True)
        # 单独对当前 assistant 回复进行编码。
        # 不添加额外特殊 Token，避免与完整对话模板产生重复标记。
        # 最后追加 EOS Token，明确告诉模型当前回复已经结束。
        target = tok.encode(msg["content"], add_special_tokens=False) + [
            tok.eos_token_id
        ]
        # 计算当前回复在完整 Token 序列中的结束位置。
        end = len(prefix) + len(target)
        # 校验单独编码的回复与完整对话中的 Token 是否完全一致。
        # 这是为了避免分词边界变化造成标签位置错位，
        # 否则模型可能会在错误的位置计算训练损失。
        if ids[:end] != prefix + target:
            raise ValueError("聊天模板与回复边界不匹配")
        # 恢复当前 assistant 回复对应的训练标签。
        # 只有客服回复正文及 EOS Token 参与损失计算。
        labels[len(prefix) : end] = target
    # 返回 Hugging Face Trainer 所需的标准数据格式。
    # attention_mask 全部为 1，表示当前序列中的 Token 均为有效输入。
    return dict(input_ids=ids, attention_mask=[1] * len(ids), labels=labels)


def collate(pad_id):
    """
    按批内最长序列动态补齐。样本长度不一，默认 collator 无法堆叠成张量。
    input_ids 用 pad_id 补齐，attention_mask 补 0，labels 补 -100（不参与损失）。
    """
    def fn(features):
        longest = max(len(f["input_ids"]) for f in features)
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        for f in features:
            pad = longest - len(f["input_ids"])
            batch["input_ids"].append(f["input_ids"] + [pad_id] * pad)
            batch["attention_mask"].append(f["attention_mask"] + [0] * pad)
            batch["labels"].append(f["labels"] + [-100] * pad)
        return {k: torch.tensor(v) for k, v in batch.items()}
    return fn


def configure(model, nf4):
    """
    配置模型的 LoRA 微调参数。
    nf4=True：
        表示使用 NF4 量化模型，需要先进行 k-bit 训练准备。
    nf4=False：
        表示使用非量化模型，直接配置 LoRA。
    LoRA 通过在原始模型的指定线性层中注入低秩矩阵，
    只训练新增的适配器参数，而不更新基座模型的原始权重。
    """
    # 对量化模型进行训练前准备。
    # 包括处理输入梯度、归一化层等，使模型能够正常进行低比特微调。
    # 这里就是Qlora 量化微调的关键
    if nf4:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    # 训练阶段关闭 KV Cache。
    # KV Cache 主要用于推理阶段加速自回归生成，
    # 训练时通常不需要开启，并且会增加显存占用。
    model.config.use_cache = False
    # 创建 LoRA 配置并将适配器注入基座模型。
    return get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",  # 自回归语言模型任务
            r=16,  # LoRA 低秩矩阵的秩
            lora_alpha=32,  # LoRA 缩放系数
            lora_dropout=0.05,  # LoRA 分支的 Dropout 概率
            # 指定需要注入 LoRA 的模型模块。
            # q/k/v/o_proj：注意力机制中的查询、键、值和输出投影层。
            # gate/up/down_proj：前馈网络中的门控、升维和降维投影层。
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        ),
    )


def train(nf4=False):
    """
    执行电商客服模型的 LoRA 微调训练。
    nf4=False：使用非 NF4 量化模型。
    nf4=True：使用 NF4 量化模型。
    整体流程：
    1. 解析训练参数。
    2. 固定随机种子，保证实验具有可复现性。
    3. 加载 Tokenizer，并对训练集和验证集进行编码。
    4. 根据 --check 参数决定是否只进行数据检查。
    5. 检查 CUDA 环境并加载基座模型。
    6. 配置 LoRA，创建 Trainer。
    7. 执行训练，并保存 LoRA 适配器和 Tokenizer。
    """
    # 定义命令行参数，支持通过命令行调整训练配置。
    parser = argparse.ArgumentParser()
    # 仅检查数据集编码结果，不加载基座模型，也不启动 GPU 训练。
    parser.add_argument("--check", action="store_true")
    # 训练轮数，默认完整遍历训练集 3 次。
    parser.add_argument("--epochs", type=int, default=3)
    # 学习率，默认设置为 5e-5。
    parser.add_argument("--lr", type=float, default=5e-5)
    # CPU 训练精度：auto 在检测到 AVX512-BF16/AMX 时使用 bf16，否则 fp32。
    parser.add_argument("--cpu-dtype", choices=["auto", "fp32", "bf16"], default="auto")
    # 梯度检查点：auto 时仅在显存不足 16GB 的 GPU 上开启；CPU 关闭（32GB 内存足够）。
    parser.add_argument("--grad-checkpointing", choices=["auto", "on", "off"], default="auto")
    # torch.compile 加速：GPU 上自动尝试开启（需要 torch>=2.1、triton 和 gcc），
    # CPU 需手动加 --compile；--no-compile 可关闭。
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    # 从 output_dir 下最新的 checkpoint 继续训练。
    parser.add_argument("--resume", action="store_true")
    # 可选：每 N 个优化步保存一次 checkpoint；默认按 epoch 保存。
    parser.add_argument("--save-steps", type=int, default=None)
    # 每步批大小和梯度累积步数；默认保持有效批次 8（GPU 4×2，CPU 2×4）。
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    args = parser.parse_args()
    data, valid = DATA, VALID
    # 判断是否要使用 NF4 量化模型 （Qlora 微调）
    destination = adapter(nf4)
    print("训练集", data, "验证集", valid, "输出目录", destination)
    # 固定随机种子，尽可能保证数据处理和训练过程的可复现性。
    set_seed(42)
    # 加载与基座模型匹配的 Tokenizer。
    tok = tokenizer()
    # 读取训练集，并将每条多轮对话转换为模型训练格式。
    rows = [encode(tok, row) for row in read(data)]
    # 读取验证集，使用与训练集完全相同的编码方式。
    validation = [encode(tok, row) for row in read(valid)]
    # 输出数据集基本信息，便于检查数据读取和编码是否正常。
    print("验证样本数", len(validation))
    print("样本数", len(rows), "最长序列", max(len(r["labels"]) for r in rows))
    # 如果指定 --check，到这里就结束程序。
    # 此时已经完成训练集和验证集的读取与编码，
    # 但尚未加载基座模型，也不会检查 GPU 环境。
    if args.check:
        return

    # 检测是否可用 CUDA GPU，否则回退到 CPU 训练（如魔搭 8 核 CPU 工作区）。
    cuda = torch.cuda.is_available()
    # CPU 精度与 dtype 选择。
    if not cuda:
        if nf4:
            # NF4 依赖 bitsandbytes 的 CUDA 内核，CPU 无法使用。
            raise RuntimeError("NF4 量化训练需要 CUDA GPU，CPU 环境请使用普通 LoRA 脚本")
        from ecommerce_v3 import model_dir
        model_dir()  # 本地无基座时先从魔搭下载，避免训练开始后才下载
        # 8 核 CPU 下使用全部线程；训练框环境里通常已经是 CPU 版本的 PyTorch。
        threads = os.cpu_count() or 8
        torch.set_num_threads(threads)
        use_cpu_bf16 = args.cpu_dtype == "bf16" or (
            args.cpu_dtype == "auto" and cpu_bf16_supported()
        )
        print(f"未检测到 CUDA GPU，使用 CPU 训练，线程数 {threads}，"
              f"精度 {'bfloat16' if use_cpu_bf16 else 'float32'}")
    else:
        use_cpu_bf16 = False
        vram = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        print(f"使用 GPU：{torch.cuda.get_device_name(0)}，显存 {vram:.1f}GB")

    # 检查当前 GPU 是否支持 BF16 精度。
    # 支持 BF16 时优先使用 BF16，否则使用 FP16。
    bf16 = use_cpu_bf16 or (cuda and torch.cuda.is_bf16_supported())
    # CPU bf16 时权重直接以 bfloat16 加载（约 6GB），否则保持默认精度。
    model = configure(base(nf4, dtype=torch.bfloat16 if use_cpu_bf16 else None), nf4)
    # 兼容不同版本 Transformers 的参数命名差异。
    params = signature(TrainingArguments).parameters
    strategy = "eval_strategy" if "eval_strategy" in params else "evaluation_strategy"
    # 旧版本使用 no_cuda，新版本使用 use_cpu 指定 CPU 训练。
    device_args = {}
    if "use_cpu" in params:
        device_args["use_cpu"] = not cuda
    elif "no_cuda" in params:
        device_args["no_cuda"] = not cuda
    # GPU 显存充足（>=16GB）时关闭梯度检查点，约省 30% 时间；显存小则开启省显存。
    vram = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3 if cuda else 0
    checkpointing = (
        args.grad_checkpointing == "on"
        or (args.grad_checkpointing == "auto" and cuda and vram < 16)
    )
    # GPU 增大单步 batch 提高利用率，CPU 保持小 batch；有效批次仍为 8。
    batch_size = args.batch_size or (4 if cuda else 2)
    grad_accum = args.grad_accum or (2 if cuda else 4)
    print(f"训练配置：batch_size={batch_size}，grad_accum={grad_accum}，"
          f"梯度检查点={'开' if checkpointing else '关'}")
    # torch.compile：GPU 默认尝试开启，条件不满足时自动跳过。
    def can_compile():
        try:
            major, minor = (int(x) for x in torch.__version__.split(".")[:2])
        except ValueError:
            return False
        if (major, minor) < (2, 1):
            return False
        if cuda and importlib.util.find_spec("triton") is None:
            return False
        return shutil.which("gcc") is not None
    want_compile = args.compile or (cuda and not args.no_compile)
    compile_on = want_compile and can_compile() and "torch_compile" in params
    if want_compile and not compile_on:
        print("torch.compile 条件不满足（需 torch>=2.1、triton、gcc），已跳过")
    elif compile_on:
        print("已开启 torch.compile（首次训练会先编译，需要几分钟）")

    # 配置 Hugging Face Trainer 的训练参数。
    settings = TrainingArguments(
        # 每完成一个 Epoch，就执行一次验证。
        **{strategy: "epoch"},
        **device_args,
        # 验证阶段每批处理多条样本（collator 会自动补齐）。
        per_device_eval_batch_size=8 if cuda else 1,
        # 验证时只计算 Loss，不缓存完整预测结果。
        # 对于语言模型训练，可以减少不必要的显存占用。
        prediction_loss_only=True,
        # LoRA 适配器的输出目录。
        output_dir=destination,
        # 设置优化器的学习率。
        learning_rate=args.lr,
        # 设置训练轮数。
        num_train_epochs=args.epochs,
        # 每张 GPU（或 CPU）每次处理的训练样本数。
        per_device_train_batch_size=batch_size,
        # 累积 grad_accum 次梯度后再执行一次参数更新。
        # 有效批次大小为 8。
        gradient_accumulation_steps=grad_accum,
        # GPU 上根据能力选择 BF16 或 FP16；CPU 原生支持时可开启 BF16。
        bf16=bf16,
        fp16=cuda and not bf16,
        # 梯度检查点用计算时间换内存。
        gradient_checkpointing=checkpointing,
        # 使用非重入式梯度检查点实现，兼容 PEFT 的训练场景。
        # https://chatgpt.com/share/6b2a1dff-ca78-83ec-9271-990ec3cb5a7b
        gradient_checkpointing_kwargs={"use_reentrant": False} if checkpointing else None,
        # NF4 量化训练使用 8-bit 分页 AdamW 优化器，
        # 非量化训练使用 PyTorch 原生 AdamW 优化器。
        optim="paged_adamw_8bit" if nf4 else "adamw_torch",
        # 每个 Epoch（或每 N 步）保存一次模型检查点，最多保留最近 2 个以节省磁盘。
        save_strategy="steps" if args.save_steps else "epoch",
        save_steps=args.save_steps or 500,
        save_total_limit=2,
        # 每训练 5 个优化步骤记录一次训练日志。
        logging_steps=5,
        # CPU 上关闭 DataLoader 锁页内存，避免无意义开销和警告。
        dataloader_pin_memory=cuda,
        # CPU 上 DataLoader 多进程会复制内存且收益有限，保持单进程。
        dataloader_num_workers=0,
        # torch.compile 加速。
        **({"torch_compile": True} if compile_on else {}),
        # 不启用 WandB 等外部实验跟踪平台。
        report_to="none",
        # 设置训练随机种子。
        seed=42
    )

    # 创建 Trainer，将模型、训练参数、训练集和验证集关联起来。
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    trainer = Trainer(
        model=model, args=settings, train_dataset=rows, eval_dataset=validation,
        data_collator=collate(pad_id),
        lengths=[len(r["input_ids"]) for r in rows],
    )
    # 从最近的 checkpoint 恢复训练。
    resume = bool(args.resume and list(Path(destination).glob("checkpoint-*")))
    if args.resume and not resume:
        print("未找到 checkpoint，从头开始训练")
    # 启动模型微调训练。
    # Trainer 会按照配置自动执行训练、验证、日志记录和检查点保存。
    trainer.train(resume_from_checkpoint=resume)
    # 保存最终训练完成的 LoRA 适配器。
    # 这里保存的是适配器权重，而不是完整基座模型。
    # 后续推理时需要重新加载原始基座模型，再挂载该适配器。
    trainer.save_model(destination)
    # 保存 Tokenizer 配置和词表相关文件。
    # 由于本次训练没有扩充词表，因此无需重新调整模型词嵌入层。
    tok.save_pretrained(destination)
