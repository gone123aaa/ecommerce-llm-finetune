import argparse
import os
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from prepare_ecommerce_v3 import SYSTEM

# 兼容本地 Hugging Face 缓存路径和魔搭下载路径；也可用环境变量 ECOMMERCE_MODEL 覆盖。
MODEL_CANDIDATES = [
    "./model/Qwen/Qwen2___5-3B-Instruct",
    "./model/Qwen/Qwen2.5-3B-Instruct",
]
MODEL = os.environ.get("ECOMMERCE_MODEL") or next(
    (p for p in MODEL_CANDIDATES if Path(p).exists()), MODEL_CANDIDATES[1]
)
_resolved = None


def model_dir():
    """
    返回基座模型目录。目录不存在时从魔搭下载（CPU 工作区没有本地模型缓存）。
    下载路径与 demo_02_download_qwen_model.py 一致，均为 ./model/Qwen/Qwen2.5-3B-Instruct。
    """
    global _resolved
    if _resolved:
        return _resolved
    if Path(MODEL).exists():
        _resolved = MODEL
    else:
        from modelscope.hub.snapshot_download import snapshot_download
        _resolved = snapshot_download("Qwen/Qwen2.5-3B-Instruct", cache_dir="./model")
    return _resolved


def output(nf4):
    return ("output_qlora_" if nf4 else "output_") + "v3"


def adapter(nf4):
    return output(nf4) + "/ecommerce_customer_service_lora"


def tokenizer():
    return AutoTokenizer.from_pretrained(model_dir(), local_files_only=True)


def chat_ids(tok, messages, add_generation_prompt=False):
    """
    将对话编码为 token id 列表。
    兼容新旧版 transformers：apply_chat_template(tokenize=True) 可能返回 list，
    也可能返回 BatchEncoding（新版默认行为）。
    """
    out = tok.apply_chat_template(messages, tokenize=True,
                                  add_generation_prompt=add_generation_prompt)
    if not isinstance(out, list):
        out = out["input_ids"]
    return list(out)


def cpu_bf16_supported():
    """
    检测 CPU 是否原生支持 bfloat16 计算（Intel AVX512-BF16 或 AMX）。
    原生支持时 bf16 比 fp32 更快且权重只占一半内存，否则不启用。
    仅 Linux 下可通过 /proc/cpuinfo 判断，Windows/未知环境返回 False。
    """
    try:
        info = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    return "avx512_bf16" in info or "amx_bf16" in info


def base(nf4=False, dtype=None):
    cuda = torch.cuda.is_available()
    if dtype is None:
        dtype = torch.float32
        if cuda:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    options = {}
    if nf4:
        if not cuda:
            raise RuntimeError("NF4 需要 CUDA")
        # NF4 压缩基座权重，计算时使用上面选定的浮点精度。
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    return AutoModelForCausalLM.from_pretrained(
        model_dir(), torch_dtype=dtype, device_map={"": 0 if cuda else "cpu"},
        # 优先使用 PyTorch 内置 SDPA 注意力（GPU 上更快且省显存）。
        attn_implementation="sdpa",
        local_files_only=True, **options)


def load(nf4=False, path=None):
    model = base(nf4)
    # 基座对照组不传适配器路径，其余组在同一基座上加载各自的权重。
    if path:
        model = PeftModel.from_pretrained(model, path)
    return model.eval()


V3_SYSTEM = SYSTEM + (
    "根据语境自然问候，追问时直接承接已知信息。遇到问题先回应具体困扰，再给可行步骤。"
    "只追问缺失信息，不重复寒暄或机械送祝福。"
)


def history():
    return [{"role": "system", "content": V3_SYSTEM}]


@torch.inference_mode()
def reply(model, tok, messages, question, limit=256):
    messages.append({"role": "user", "content": question})
    # 在最后一条用户消息后补上客服角色标记，让模型从回复正文开始生成。
    # 兼容新旧版 transformers：旧版返回张量，新版 return_tensors 返回 BatchEncoding。
    enc = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                  return_tensors="pt")
    if torch.is_tensor(enc):
        ids, attention = enc, torch.ones_like(enc)
    else:
        ids = enc["input_ids"]
        attention = enc["attention_mask"] if "attention_mask" in enc else torch.ones_like(ids)
    ids, attention = ids.to(model.device), attention.to(model.device)
    # 交互和评测共用贪心解码，减少随机采样对对照实验的干扰。
    result = model.generate(ids, attention_mask=attention,
                            max_new_tokens=limit, do_sample=False, num_beams=1,
                            # 覆盖基座自带的采样参数，避免贪心解码时触发配置警告。
                            temperature=None, top_p=None, top_k=None,
                            pad_token_id=tok.pad_token_id)
    # 生成结果包含输入前缀，只将新生成的部分写回对话历史。
    answer = tok.decode(result[0, ids.size(1):], skip_special_tokens=True).strip()
    answer = answer or "方便再说明一下具体情况吗？"
    messages.append({"role": "assistant", "content": answer})
    # 保留系统提示和最近 9 轮完整问答。这里按消息数裁剪，不限制 token 总数。
    if len(messages) > 19:
        del messages[1:-18]
    return answer


def chat(nf4=False):
    parser = argparse.ArgumentParser()
    parser.parse_args()
    path = adapter(nf4)
    print("适配器", path)
    tok = tokenizer()
    model = load(nf4, path)
    messages = history()
    print("输入 reset 或 /reset 开始新场景，exit 退出。")
    while True:
        question = input("用户：").strip()
        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            break
        # 仅重建对话历史，复用已加载的基座和适配器。
        if question.lower() in ("reset", "/reset"):
            messages = history()
            print("对话历史已清空，可以开始新场景。")
            continue
        print("助手：", reply(model, tok, messages, question))
