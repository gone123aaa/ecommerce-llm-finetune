# 👉 指定 Python 文件编码为 UTF-8，避免中文乱码问题
# ===========================
# 📦 依赖说明（版本非常重要）
# ===========================
# pip install -U transformers==4.40.2 trl==0.8.6 peft==0.10.0 accelerate==0.30.1 datasets
# ⚠️ 影响点：
# - trl / transformers 版本不匹配 → SFTTrainer 可能报错或不支持 packing
# - accelerate 版本影响多卡/显存调度
import torch  #  PyTorch 深度学习框架（核心训练引擎）
import sys
import os
import pathlib
import warnings

# LoraConfig:用来做微调的一些配置
# get_peft_model ：两个参数 第一个是原模型， 第二个参数 配置信息
from peft import LoraConfig, get_peft_model

# load_dataset ：加载数据集
from datasets import load_dataset

# 模型训练的时候使用它
# pip install  trl
from trl import SFTTrainer  # 监督微调（给了标准答案的微调就是监督微调）

# ⚠️ 屏蔽无关 warning（不会影响训练速度，但影响日志清晰度）
warnings.filterwarnings("ignore", message="Could not find a config file")

# ================= Windows 编码修复 =================
# 👉 防止 Windows 下中文输出乱码
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
os.environ["PYTHONUTF8"] = "1"  # 👉 强制 Python UTF-8 模式
_original_read_text = pathlib.Path.read_text


def _patched_read_text(self, encoding=None, errors=None):
    # 👉 强制 pathlib 用 utf-8 读文件
    return _original_read_text(self, encoding="utf-8", errors=errors)


pathlib.Path.read_text = _patched_read_text
# ==================================================
# 从transformers 是一个工具库 （hugging face 的一个工具库）
# AutoTokenizer 将token和id互相转换
# TrainingArguments 用来配置微调的参数

from transformers import (
    AutoModelForCausalLM,  # 帮助导入模型
    AutoTokenizer,  # 帮助创建分词器
    TrainingArguments,  # 处理训练参数
)

# ================= 配置区域 =================
# 模型路径（本地 Qwen2.5）
# 影响速度：模型越大 → 越慢
# 原始模型所在的目录 （直接使用之前模块中的模型即可，选择1.5b规模即可）
# 就是要微调的基座模型
MODEL_PATH = "./model/Qwen/Qwen2.5-1.5B-Instruct"
# 准备微调的数据，质量不是很高，但是现在学习的案例使用也足够了。
DATA_PATH = "./data/alpaca_zh_medical_cleaned.json"
#  输出模型保存目录：lora微调之后会产生一个权重文件，这里设置的就是该文件的保存目录
OUTPUT_DIR = "./my_output_qwen2.5_lora"
# 【关键性能参数】
#  ✔ 384 = 中等速度
#  ✔ 512 = 慢 2x
#  ✔ 1024 = 慢 8x

# 序列的最大长度，训练的时候 如果输入太长就截断
MAX_SEQ_LENGTH = 384

# ================= 检查 GPU =================
if not torch.cuda.is_available():
    print("❌ 未检测到 GPU")
    exit(1)

print("🚀 使用GPU:", torch.cuda.get_device_name(0))
#  确认 GPU 是否可用

# ================= 1. 加载 tokenizer =================
# trust_remote_code=True ： 允许执行模型自定义代码（Qwen必须）
# 如果设置为False 此时只允许执行 官方给定的一些代码


tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

# 没有 pad_token 会导致 batch 错误
# 比如："<|im_end|>
# 填充 不足384的时候就使用 pad_token 来填充
tokenizer.pad_token = tokenizer.eos_token

# ================= 2. 加载模型 =================
print("🚀 正在加载模型...")
# 加载原始模型
# 因果大模型就是在推理的时候使用的是自回归模式，在训练的时候使用了掩码机制
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,  #
    device_map="auto",  #  GPU自动分配（多GPU/显存优化） 你可以删除 因为你没有GPU
    trust_remote_code=True,  # 远程代码信任
    # torch_dtype=torch.float16,
    torch_dtype=torch.bfloat16,  # 模型以什么精度加载到内存中  （半精度类型）
)

print("✅ 模型加载成功")
#  关键性能点：
# - bf16：稳定但部分GPU可能慢
# - fp16：通常更快（你后面已经改了fp16，这是正确的）
"""
target_modules=[
    "q_proj", "k_proj", "v_proj", "o_proj",   # Attention 全部
    "gate_proj", "up_proj", "down_proj"       # MLP / Feed-Forward 全部
]
"""

# ================= 3. 配置 LoRA =================
# 配置微调的一些核心参数（超参数）
peft_config = LoraConfig(
    r=16,  # 秩经过大量的实验 如果没有特殊要求 就是16，但是如果任务特别复杂可以设置为 32
    lora_alpha=32,  # 微调的模型 对原模型影响的权重，一般设置为 2 * r
    lora_dropout=0.1,  # 只是对lora分支做dropout,随机丢弃一部分Lora 的输出，目的是防止过拟合 提高泛化能力
    bias="none",  # 偏置
    task_type="CAUSAL_LM",  # task_type：任务类型表示你要微调的模型是什么类型 ， 字生成  有因果掩码
    target_modules=[  # 要微调目标层
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
)
#
# 给原模型“插入 LoRA 层”，并冻结原参数
# 参数中 model：原来的模型
# 生成的 model 是在原模型的基础上插入 Lora层

model = get_peft_model(model, peft_config)
# 👉 输出可训练参数比例（LoRA通常 <1%）
# 参与训练的参数 数量 和原模型的参数数量
model.print_trainable_parameters()
# ================= 4. 加载数据 =================
dataset = load_dataset("json", data_files=DATA_PATH)
# 👉 读取 json 数据
#  把原始数据的顺序打乱之后再选择
# dataset["train"] = dataset["train"].shuffle(seed=42).select(range(60000))
# 选择前面的10000条数据进行微调
dataset["train"] = dataset["train"].select(range(100))
# 👉 debug用：只取100条数据（⚡会加快测试速度）
"""
  zip函数：就是把多个列表“一一配对打包”在一起
    {
        instruction: "介绍一下机器学习"
        input: ""
        output: "机器学习是..."
    }
    转换：    
        用户：介绍一下机器学习 
        助手：机器学习是...<eos>
"""
"""
    dataset = dataset.map(formatting_func, batched=True)
            |
            |
            v
    在 map代码中会分批取得数据整理
    examples = {
        "instruction": ["请根据患者的问题给出医学建议：", "请根据患者的问题给出医学建议：","请根据患者的问题给出医学建议："],
        "input": ["颅咽管瘤手术成功率...", "预防前列腺癌知识...","直肠癌术后转移怎样..."],
        "output": ["可以手术...", "前列腺癌的再次...","你说的情况已经转移..."]
    }
            |
            |
            v
    formatting_func
            |
            |
            v
    # 将数据组装成元组（之前详细分析过的）
    zip(
        examples["instruction"],
        examples["input"],
        examples["output"]
    )
            |
            |
            v
    得到元组列表如下：
    [
        ("请根据患者的问题给出医学建议：", "颅咽管瘤手术成功率", "可以手术"),
        ("请根据患者的问题给出医学建议：", "预防前列腺癌知识", "前列腺癌的再次"),
        ("请根据患者的问题给出医学建议：", "直肠癌术后转移怎样...", "你说的情况已经转移")
    ]
"""


# 将原始数据转换为当前大模型 所需要的格式
def formatting_func(examples):
    texts = []
    for instruction, input_text, output in zip(
        examples["instruction"], examples["input"], examples["output"]
    ):
        messages = [
            {"role": "user", "content": instruction + "\n" + input_text},
            {"role": "assistant", "content": output},
        ]

        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )

        texts.append(text)
    # print("texts", texts)
    return {"text": texts}


#  batched=True ：将原始数据 分批次处理 每一次取一批数据
#  formatting_func：处理数据的函数
dataset = dataset.map(formatting_func, batched=True)
# ⚡ 影响速度：
# - map 是 CPU 处理
# - 大数据集这里可能是瓶颈（可预tokenize优化）
# ================= 5. 训练参数 =================
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,  # 模型微调完毕之后保存的路径
    num_train_epochs=5,  # 训练的轮数
    # ⚡ batch越大 → GPU利用率越高（但显存更吃紧）
    # 每个设备 单位时间内 处理的样本是 2个 过程就是前向传播+反向传播，但是现在不做参数更新，而是记录梯度
    per_device_train_batch_size=2,
    # 累计4个步骤之后才进行更新，等价于 batch_size=8 。比如  此时可以求8个样本得到的梯度的平均值
    gradient_accumulation_steps=4,
    #  是否会影响训练的速度吗？
    logging_steps=10,  # 每隔10步打印一次日志  样本数/batch_size=总步数
    # ⚡ 影响速度：日志太频繁会拖慢训练（IO）
    save_strategy="epoch",  # 每训练一轮就保存一次模型
    # ⚡ 影响速度：每个epoch保存一次（磁盘IO较慢）
    save_total_limit=3,
    learning_rate=1e-4,  # 学习率
    fp16=False,  # 精度更高
    bf16=True,
    max_grad_norm=0.3,  # 梯度裁剪 防止梯度爆炸，当梯度大于0.3的时候 强制变为0.3
    warmup_steps=200,  # 前面200个step 从0上升到 1e-4
    lr_scheduler_type="cosine",  #   constant  linear  余弦退火
    report_to="none",  # 不需要报告
)
# 这三个参数（learning_rate=1e-4， warmup_steps=200， lr_scheduler_type="cosine"）的组合，
# 是SFT微调中一个经典且高效的配置。它的核心效果是：通过预热机制平稳启动，再通过余弦退火在训练后期精细收敛，
# 从而在模型适应能力和最终性能之间取得良好平衡。
# 预热阶段结束后，学习率不会保持不变，而是会按照余弦曲线的轨迹，
# 从峰值1e-4逐渐衰减到接近0。这种平滑的衰减方式，允许模型在训练后期以更小的步伐“探索”损失函数的平坦区域，有助于找到更优的收敛点

# ================= 6. Trainer =================
# SFTTrainer：专门用来进行监督微调的 训练器，本质自动完成 文本--->token --->loss --->训练
# 实例化一个训练器对象
trainer = SFTTrainer(
    model=model,  # 原始模型+Lora结构后的模型
    train_dataset=dataset["train"],  # 训练数据 （500）
    args=training_args,  # 训练的超参数
    tokenizer=tokenizer,  # 分词器
    dataset_text_field="text",  # 训练数据中要关注的列是 text，与 formatting_func 函数的 return  {"text":texts}
    max_seq_length=MAX_SEQ_LENGTH,
)
# =================  7. 开始训练  =================
print("🔥 开始训练...")
trainer.train()
# 👉 启动训练主循环
# 6250 = 100/(2*4)   *10
# 总步数 =数据量/(批次大小*梯度累积步数)  * epoch数
