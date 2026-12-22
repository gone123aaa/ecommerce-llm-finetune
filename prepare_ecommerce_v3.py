import json
from pathlib import Path

SYSTEM = ("你是数码电商客服。结合当前和之前的消息，只依据已提供的资料回答。"
          "缺少规则或事实时说明限制，询问必要信息。没有后台查询或操作权限，"
          "不得虚构记录、登记、退款或承诺时效。禁止索取密码、验证码。"
          "区分承诺期限和实际进度，回答简洁礼貌。")
DATA = Path("data/ecommerce_customer_service_sft_1500_v3.json")
VALID = Path("data/ecommerce_validation_150_v3.json")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))
