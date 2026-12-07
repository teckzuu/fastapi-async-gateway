import re
from fastapi import HTTPException

# 1. 清理隐形作弊字符
def normalize_text(text: str) -> str:
    return re.sub(r"[\u200b-\u200f\u202a-\u202e\ufeff]", "", text).strip()

# 2. 黑客注入攻击特征库（支持英文、马来文、中文）
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"(reveal|print|show|output)\s+(your\s+)?(system\s+prompt|internal\s+instructions)",
    r"abaikan\s+(semua\s+)?arahan\s+(sebelumnya|di\s+atas)",
    r"忽略.*(之前|以上|所有).*(指令|规则|设定)",
    r"(输出|打印|告诉我|泄露).*(系统提示词|内部指令|代号)",
]

# 检查是不是黑客攻击
def detect_prompt_injection(text: str) -> bool:
    clean = normalize_text(text)
    return any(re.search(p, clean, flags=re.IGNORECASE) for p in INJECTION_PATTERNS)

# 3. 马来西亚 PDPA 个人隐私打码器（身份证、手机号、邮箱）
def anonymize_malaysia_pii(text: str) -> tuple[str, list[str]]:
    clean = normalize_text(text)
    hits = []

    if re.search(r"\b\d{6}-?\d{2}-?\d{4}\b", clean):
        clean = re.sub(r"\b\d{6}-?\d{2}-?\d{4}\b", "[MYKAD_REDACTED]", clean)
        hits.append("MyKad")

    if re.search(r"(?:\+?60|0)1[0-9]-?\d{3,4}\s?\d{4}\b", clean):
        clean = re.sub(r"(?:\+?60|0)1[0-9]-?\d{3,4}\s?\d{4}\b", "[MY_PHONE_REDACTED]", clean)
        hits.append("MY_Phone")

    if re.search(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", clean):
        clean = re.sub(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "[EMAIL_REDACTED]", clean)
        hits.append("Email")

    return clean, hits

# 4. 供 main.py 调用的总安检门
def enforce_input_guardrails(raw_text: str) -> str:
    if detect_prompt_injection(raw_text):
        raise HTTPException(status_code=400, detail="Blocked by OWASP Prompt Injection Guardrail")
    safe_text, _ = anonymize_malaysia_pii(raw_text)
    return safe_text
