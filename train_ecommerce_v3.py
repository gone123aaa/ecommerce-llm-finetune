import argparse
import torch
from transformers import Trainer, TrainingArguments, set_seed
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from ecommerce_v3 import adapter, base, tokenizer
from prepare_ecommerce_v3 import DATA, VALID, read
from inspect import signature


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

    # 检查当前环境是否存在可用的 CUDA GPU。
    # 本训练脚本不支持在 CPU 上执行正式训练。
    if not torch.cuda.is_available():
        raise RuntimeError("训练需要 CUDA 版 PyTorch 和可用 GPU")

    # 检查当前 GPU 是否支持 BF16 精度。
    # 支持 BF16 时优先使用 BF16，否则使用 FP16。
    # 混合精度训练可以降低显存占用并提高训练效率。
    bf16 = torch.cuda.is_bf16_supported()
    # 加载基座模型，并根据 nf4 参数配置对应的 LoRA 适配器。
    model = configure(base(nf4), nf4)
    # 兼容不同版本 Transformers 的参数命名差异。
    # 新版本使用 eval_strategy，部分旧版本使用 evaluation_strategy。
    strategy = (
        "eval_strategy"
        if "eval_strategy" in signature(TrainingArguments).parameters
        else "evaluation_strategy"
    )

    # 配置 Hugging Face Trainer 的训练参数。
    settings = TrainingArguments(
        # 每完成一个 Epoch，就执行一次验证。
        **{strategy: "epoch"},
        # 验证阶段每次处理一条样本。
        per_device_eval_batch_size=1,
        # 验证时只计算 Loss，不缓存完整预测结果。
        # 对于语言模型训练，可以减少不必要的显存占用。
        prediction_loss_only=True,
        # LoRA 适配器的输出目录。
        output_dir=destination,
        # 设置优化器的学习率。
        learning_rate=args.lr,
        # 设置训练轮数。
        num_train_epochs=args.epochs,
        # 每张 GPU 每次只处理一条训练样本。
        per_device_train_batch_size=2,
        # 累积 8 次梯度后再执行一次参数更新。
        # 相当于单卡有效批次大小为 8。
        gradient_accumulation_steps=4,
        # 根据 GPU 能力选择 BF16 或 FP16 混合精度。
        bf16=bf16,
        fp16=not bf16,
        # 开启梯度检查点，通过反向传播时重新计算部分中间结果，
        # 以计算时间换取更低的显存占用。
        gradient_checkpointing=True,
        # 使用非重入式梯度检查点实现，兼容 PEFT 的训练场景。
        # https://chatgpt.com/share/6b2a1dff-ca78-83ec-9271-990ec3cb5a7b
        gradient_checkpointing_kwargs={"use_reentrant": False},
        # NF4 量化训练使用 8-bit 分页 AdamW 优化器，
        # 非量化训练使用 PyTorch 原生 AdamW 优化器。
        optim="paged_adamw_8bit" if nf4 else "adamw_torch",
        # 每个 Epoch 保存一次模型检查点。
        save_strategy="epoch",
        # 每训练 5 个优化步骤记录一次训练日志。
        logging_steps=5,
        # 不启用 WandB 等外部实验跟踪平台。
        report_to="none",
        # 设置训练随机种子。
        seed=42
    )

    # 创建 Trainer，将模型、训练参数、训练集和验证集关联起来。
    trainer = Trainer(
        model=model, args=settings, train_dataset=rows, eval_dataset=validation
    )
    # 启动模型微调训练。
    # Trainer 会按照配置自动执行训练、验证、日志记录和检查点保存。
    trainer.train()
    # 保存最终训练完成的 LoRA 适配器。
    # 这里保存的是适配器权重，而不是完整基座模型。
    # 后续推理时需要重新加载原始基座模型，再挂载该适配器。
    trainer.save_model(destination)
    # 保存 Tokenizer 配置和词表相关文件。
    # 由于本次训练没有扩充词表，因此无需重新调整模型词嵌入层。
    tok.save_pretrained(destination)
