import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from prepare_ecommerce_v3 import SYSTEM

MODEL = "./model/Qwen/Qwen2___5-3B-Instruct"


def output(nf4):
    return ("output_qlora_" if nf4 else "output_") + "v3"


def adapter(nf4):
    return output(nf4) + "/ecommerce_customer_service_lora"


def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL, local_files_only=True)


def base(nf4=False):
    cuda = torch.cuda.is_available()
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
        MODEL, torch_dtype=dtype, device_map={"": 0 if cuda else "cpu"},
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
    ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                  return_tensors="pt").to(model.device)
    # 交互和评测共用贪心解码，减少随机采样对对照实验的干扰。
    result = model.generate(ids, attention_mask=torch.ones_like(ids),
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
