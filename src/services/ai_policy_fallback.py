"""
当模型返回策略性拒答而不是 JSON 时，构造一个结构化高风险结果。
"""

from __future__ import annotations

from typing import Optional


_REFUSAL_MARKERS = (
    "i cannot perform this analysis",
    "i cannot help",
    "i will not",
    "cannot help build tooling",
    "不能帮助",
    "无法帮助",
    "不会帮助",
)

_RISK_MARKERS = {
    "未授权转售": (
        "unauthorized resale",
        "未经授权",
        "转售",
        "resale",
    ),
    "共享账号": (
        "account sharing",
        "共享账号",
        "拼车",
        "shared account",
    ),
    "订阅转API": (
        "subscription to api",
        "订阅转api",
        "转api",
        "api key",
        "api key 的转售",
        "裸 key",
        "key 转售",
    ),
    "规避风控": (
        "spoofing request headers",
        "伪装请求头",
        "avoid detection",
        "绕过限制",
        "规避限制",
        "包风控",
        "dedicated ip",
        "独立 ip",
        "专用 ip",
    ),
    "条款风险": (
        "terms of service",
        "服务条款",
        "violation",
        "违反平台",
        "prohibited",
    ),
    "灰黑产渠道": (
        "gray/black market",
        "gray market",
        "黑市",
        "灰色市场",
        "违规渠道",
    ),
}


def build_policy_refusal_fallback(
    content: str,
    *,
    prompt_version: str = "EagleEye-V6.4-fallback",
) -> Optional[dict]:
    """识别“拒答 + 风险说明”文本，并转成统一的高风险 JSON。"""
    text = str(content or "").strip()
    if not text:
        return None

    lowered = text.lower()
    if not _contains_any(lowered, _REFUSAL_MARKERS):
        return None

    risk_tags = [
        tag
        for tag, markers in _RISK_MARKERS.items()
        if _contains_any(lowered, markers)
    ]
    if not risk_tags:
        return None

    evidence = "；".join(risk_tags)
    reason = "检测到账号/API Key 转售、共享订阅或规避风控等高风险信号，按违规渠道处理，不推荐。"

    return {
        "prompt_version": prompt_version,
        "is_recommended": False,
        "reason": reason,
        "risk_tags": risk_tags,
        "criteria_analysis": {
            "source_legitimacy": {
                "status": "FAIL",
                "comment": "来源存在未授权转售或不可验证风险。",
                "evidence": evidence,
            },
            "delivery_method": {
                "status": "FAIL",
                "comment": "交付形态疑似共享账号、订阅转 API 或裸 Key。",
                "evidence": evidence,
            },
            "security_history": {
                "status": "FAIL",
                "comment": "文本中出现规避风控、绕过限制或隐藏调用来源的风险信号。",
                "evidence": evidence,
            },
            "seller_type": {
                "status": "FAIL",
                "persona": "高风险中间商/违规渠道",
                "comment": "模型返回了策略性拒答；结合拒答正文中的风险说明，可直接判定为高风险违规渠道。",
                "analysis_details": {
                    "temporal_analysis": {
                        "comment": "拒答文本未提供有效的时间画像，改用风控结论兜底。",
                        "evidence": "AI 返回非 JSON 拒答，已切换为结构化风险结果。",
                    },
                    "selling_behavior": {
                        "comment": "售卖行为指向数字服务凭证、共享订阅或 API 资源转售。",
                        "evidence": evidence,
                    },
                    "buying_behavior": {
                        "comment": "该结果来自风险识别兜底，不再继续推断买家适配性。",
                        "evidence": "检测到策略性拒答，停止推荐型分析。",
                    },
                    "behavioral_summary": {
                        "comment": "整体行为逻辑更接近违规资源分发，而非可追责的正规服务商。",
                        "evidence": evidence,
                    },
                },
            },
        },
    }


def _contains_any(text: str, markers: tuple[str, ...]) -> bool:
    return any(marker.lower() in text for marker in markers)
