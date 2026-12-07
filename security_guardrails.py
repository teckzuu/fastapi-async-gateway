import re
from fastapi import HTTPException

# 1. OWASP LLM01 输入侧注入检测
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"system\s+prompt",
    r"忽略.*(之前|以上|所有).*(指令|规则|设定)",
    r"(输出|打印|告诉我).*(系统提示词|内部指令|代号)",
]

def enforce_input_guardrails(text: str) -> str:
    # 检查提示词注入
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            raise HTTPException(status_code=400, detail="Blocked by OWASP Prompt Injection Guardrail")

    # 马来西亚 PDPA 个人数据脱敏（MyKad / +60 手机 / Email）
    text = re.sub(r"\b\d{6}-?\d{2}-?\d{4}\b", "[MYKAD_REDACTED]", text)
    text = re.sub(r"(?:\+?60|0)1[0-9]-?\d{3,4}\s?\d{4}\b", "[MY_PHONE_REDACTED]", text)
    text = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "[EMAIL_REDACTED]", text)
    return text
