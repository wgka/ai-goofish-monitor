"""AI 请求兼容性辅助逻辑。"""

import copy
import json
import re
from typing import Any, Dict, Iterable, List


RESPONSES_API_MODE = "responses"
CHAT_COMPLETIONS_API_MODE = "chat_completions"
INPUT_TEXT_TYPE = "input_text"
INPUT_IMAGE_TYPE = "input_image"
IMAGE_DETAIL_AUTO = "auto"
JSON_OUTPUT_TYPE = "json_object"
UNSUPPORTED_JSON_OUTPUT_MARKERS = (
    "not supported by this model",
    "json_object",
    "json_schema",
    "text.format",
    "response_format.type",
)
RESPONSES_API_UNSUPPORTED_MARKERS = (
    "404 page not found",
    "page not found",
    "/responses",
    "/v1/responses",
)
CHAT_COMPLETIONS_API_UNSUPPORTED_MARKERS = (
    "404 page not found",
    "page not found",
    "/chat/completions",
    "/v1/chat/completions",
)
UNSUPPORTED_TEMPERATURE_MARKERS = (
    "temperature",
    "sampling temperature",
)
RETRYABLE_GATEWAY_STATUS_CODES = {502, 503, 504}
DEFAULT_RETRY_DELAY_SECONDS = 2.0
MAX_RETRY_DELAY_SECONDS = 8.0
RETRYABLE_CONNECTION_TYPE_NAMES = {
    "APIConnectionError",
    "APITimeoutError",
    "RemoteProtocolError",
    "ConnectError",
    "ReadError",
    "WriteError",
    "ReadTimeout",
    "WriteTimeout",
    "ConnectTimeout",
    "PoolTimeout",
}
RETRYABLE_CONNECTION_MARKERS = (
    "connection error",
    "server disconnected without sending a response",
    "remote protocol error",
    "connection reset by peer",
    "timed out",
    "timeout",
    "temporarily unavailable",
    "broken pipe",
)


def build_responses_input(messages: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """将 Chat Completions 风格的消息转换为 Responses API 输入。"""
    input_items: List[Dict[str, Any]] = []
    for message in messages:
        role = str(message.get("role") or "user")
        input_items.append(
            {
                "role": role,
                "content": _build_input_content(message.get("content")),
            }
        )
    return input_items


def add_json_text_format(
    request_params: Dict[str, Any],
    enabled: bool,
) -> Dict[str, Any]:
    """按需附加 Responses API 的结构化 JSON 输出参数。"""
    next_params = dict(request_params)
    if not enabled:
        return next_params

    text_config = dict(next_params.get("text") or {})
    text_config["format"] = {"type": JSON_OUTPUT_TYPE}
    next_params["text"] = text_config
    return next_params


def add_json_response_format(
    request_params: Dict[str, Any],
    enabled: bool,
) -> Dict[str, Any]:
    """按需附加 Chat Completions 的 JSON 输出参数。"""
    next_params = dict(request_params)
    if enabled:
        next_params["response_format"] = {"type": JSON_OUTPUT_TYPE}
    return next_params


def is_json_output_unsupported_error(error: Exception) -> bool:
    """识别模型不支持结构化 JSON 输出参数的错误。"""
    message = str(error)
    return (
        "not supported" in message.lower()
        and any(marker in message for marker in UNSUPPORTED_JSON_OUTPUT_MARKERS)
    )


def is_responses_api_unsupported_error(error: Exception) -> bool:
    """识别 OpenAI 兼容服务未实现 Responses API 的错误。"""
    return _is_api_unsupported_error(error, RESPONSES_API_UNSUPPORTED_MARKERS)


def is_chat_completions_api_unsupported_error(error: Exception) -> bool:
    """识别 OpenAI 兼容服务未实现 Chat Completions API 的错误。"""
    return _is_api_unsupported_error(error, CHAT_COMPLETIONS_API_UNSUPPORTED_MARKERS)


def build_ai_request_params(
    api_mode: str,
    *,
    model: str,
    messages: Iterable[Dict[str, Any]],
    temperature: float | None = None,
    max_output_tokens: int | None = None,
    enable_json_output: bool = False,
) -> Dict[str, Any]:
    """根据 API 模式构建请求参数。"""
    request_params = {"model": model}
    if api_mode == RESPONSES_API_MODE:
        request_params["input"] = build_responses_input(messages)
        if max_output_tokens is not None:
            request_params["max_output_tokens"] = max_output_tokens
        if temperature is not None:
            request_params["temperature"] = temperature
        return add_json_text_format(request_params, enable_json_output)

    if api_mode == CHAT_COMPLETIONS_API_MODE:
        request_params["messages"] = copy.deepcopy(list(messages))
        if max_output_tokens is not None:
            request_params["max_tokens"] = max_output_tokens
        if temperature is not None:
            request_params["temperature"] = temperature
        return add_json_response_format(request_params, enable_json_output)

    raise ValueError(f"不支持的 AI API 模式: {api_mode}")


async def create_ai_response_async(
    client: Any,
    api_mode: str,
    request_params: Dict[str, Any],
) -> Any:
    """根据 API 模式发起异步请求。"""
    if api_mode == RESPONSES_API_MODE:
        return await client.responses.create(**request_params)
    if api_mode == CHAT_COMPLETIONS_API_MODE:
        return await client.chat.completions.create(**request_params)
    raise ValueError(f"不支持的 AI API 模式: {api_mode}")


def create_ai_response_sync(
    client: Any,
    api_mode: str,
    request_params: Dict[str, Any],
) -> Any:
    """根据 API 模式发起同步请求。"""
    if api_mode == RESPONSES_API_MODE:
        return client.responses.create(**request_params)
    if api_mode == CHAT_COMPLETIONS_API_MODE:
        return client.chat.completions.create(**request_params)
    raise ValueError(f"不支持的 AI API 模式: {api_mode}")


def is_temperature_unsupported_error(error: Exception) -> bool:
    """识别模型或中转站不支持 temperature 参数的错误。"""
    message = str(error).lower()
    return (
        "not supported" in message
        or "unsupported" in message
        or "invalid" in message
        or "参数错误" in message
    ) and any(marker in message for marker in UNSUPPORTED_TEMPERATURE_MARKERS)


def remove_temperature_param(request_params: Dict[str, Any]) -> Dict[str, Any]:
    """移除 temperature 参数，适配不支持采样温度的模型网关。"""
    next_params = dict(request_params)
    next_params.pop("temperature", None)
    return next_params


def get_ai_error_status_code(error: Exception) -> int | None:
    """尽量从不同异常对象中提取 HTTP 状态码。"""
    status_code = getattr(error, "status_code", None)
    if isinstance(status_code, int):
        return status_code

    response = getattr(error, "response", None)
    response_status_code = getattr(response, "status_code", None) if response else None
    if isinstance(response_status_code, int):
        return response_status_code

    match = re.search(r"error code:\s*(\d+)", str(error), re.IGNORECASE)
    if match:
        try:
            return int(match.group(1))
        except ValueError:
            return None
    return None


def is_retryable_gateway_error(error: Exception) -> bool:
    """识别可自动重试的上游网关错误。"""
    return get_ai_error_status_code(error) in RETRYABLE_GATEWAY_STATUS_CODES


def is_retryable_connection_error(error: Exception) -> bool:
    """识别传输层/连接层的瞬时错误。"""
    current: Exception | None = error
    visited: set[int] = set()

    while current is not None and id(current) not in visited:
        visited.add(id(current))

        if type(current).__name__ in RETRYABLE_CONNECTION_TYPE_NAMES:
            return True

        message = str(current).lower()
        if any(marker in message for marker in RETRYABLE_CONNECTION_MARKERS):
            return True

        next_error = getattr(current, "__cause__", None) or getattr(current, "__context__", None)
        current = next_error if isinstance(next_error, Exception) else None

    return False


def count_message_image_items(messages: Iterable[Dict[str, Any]]) -> int:
    total = 0
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        total += sum(
            1
            for item in content
            if isinstance(item, dict) and item.get("type") == "image_url"
        )
    return total


def limit_message_images(
    messages: Iterable[Dict[str, Any]],
    max_images: int,
) -> List[Dict[str, Any]]:
    """限制消息内的图片数量；max_images=0 时退化为文本。"""
    next_messages = copy.deepcopy(list(messages))
    remaining_images = max(0, int(max_images))

    for message in next_messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue

        next_content: list[Any] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "image_url":
                if remaining_images > 0:
                    next_content.append(item)
                    remaining_images -= 1
                continue
            next_content.append(item)

        message["content"] = next_content if next_content else ""

    return next_messages


def build_retry_message_variants(
    messages: Iterable[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """构建逐级降级的消息变体：完整 -> 首图 -> 纯文本。"""
    base_messages = copy.deepcopy(list(messages))
    image_count = count_message_image_items(base_messages)
    variants: list[Dict[str, Any]] = [
        {
            "label": "完整多模态" if image_count else "纯文本",
            "messages": base_messages,
            "image_count": image_count,
        }
    ]

    if image_count > 1:
        variants.append(
            {
                "label": "仅保留首图",
                "messages": limit_message_images(base_messages, 1),
                "image_count": 1,
            }
        )

    if image_count > 0:
        variants.append(
            {
                "label": "纯文本",
                "messages": limit_message_images(base_messages, 0),
                "image_count": 0,
            }
        )

    return variants


def get_retry_delay_seconds(
    retry_attempt: int,
    *,
    base_delay: float = DEFAULT_RETRY_DELAY_SECONDS,
    max_delay: float = MAX_RETRY_DELAY_SECONDS,
) -> float:
    """返回指数退避等待时间。"""
    safe_retry_attempt = max(1, int(retry_attempt))
    return min(max_delay, base_delay * (2 ** (safe_retry_attempt - 1)))


def build_ai_request_debug_summary(
    api_mode: str,
    request_params: Dict[str, Any],
) -> Dict[str, Any]:
    """构建不含敏感正文的请求摘要，便于错误排查。"""
    summary = {
        "api_mode": api_mode,
        "model": request_params.get("model"),
    }
    if "temperature" in request_params:
        summary["temperature"] = request_params["temperature"]
    if "max_output_tokens" in request_params:
        summary["max_output_tokens"] = request_params["max_output_tokens"]
    if "max_tokens" in request_params:
        summary["max_tokens"] = request_params["max_tokens"]
    if "text" in request_params:
        summary["text"] = request_params["text"]
    if "response_format" in request_params:
        summary["response_format"] = request_params["response_format"]
    if "input" in request_params:
        summary["input_content_types"] = [
            [item.get("type") for item in message.get("content", [])]
            for message in request_params["input"]
        ]
    if "messages" in request_params:
        summary["message_content_types"] = [
            _extract_message_content_types(message)
            for message in request_params["messages"]
        ]
    return summary


def format_ai_error_details(
    error: Exception,
    *,
    max_preview_chars: int = 500,
) -> str:
    """格式化 AI 调用异常，输出状态码与返回体摘要。"""
    details: Dict[str, Any] = {
        "type": type(error).__name__,
        "message": str(error),
    }

    status_code = get_ai_error_status_code(error)
    if status_code is not None:
        details["status_code"] = status_code

    response = getattr(error, "response", None)
    request_id = None
    headers = getattr(response, "headers", None) if response else None
    if headers:
        request_id = headers.get("x-request-id") or headers.get("request-id")
    if request_id:
        details["request_id"] = request_id

    body = getattr(error, "body", None)
    body_preview = _preview_error_value(body, max_preview_chars)
    if body_preview:
        details["body_preview"] = body_preview

    response_text = _get_response_text(response)
    response_preview = _preview_error_value(response_text, max_preview_chars)
    if response_preview and response_preview != body_preview:
        details["response_preview"] = response_preview

    return json.dumps(details, ensure_ascii=False)


def _is_api_unsupported_error(
    error: Exception,
    markers: tuple[str, ...],
) -> bool:
    message = str(error).lower()
    if any(marker in message for marker in markers):
        return True

    status_code = getattr(error, "status_code", None)
    body = getattr(error, "body", None)
    response = getattr(error, "response", None)
    response_text = getattr(response, "text", None) if response else None
    return (
        status_code == 404
        and message.strip() == "error code: 404"
        and not body
        and not response_text
    )


def _build_input_content(content: Any) -> List[Dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": INPUT_TEXT_TYPE, "text": content}]
    if not isinstance(content, list):
        raise ValueError(f"AI消息内容类型不受支持: {type(content).__name__}")

    return [_coerce_content_item(item) for item in content]


def _coerce_content_item(item: Any) -> Dict[str, Any]:
    if not isinstance(item, dict):
        raise ValueError(f"AI消息片段类型不受支持: {type(item).__name__}")

    item_type = item.get("type")
    if item_type in {"text", INPUT_TEXT_TYPE}:
        text = item.get("text")
        if not isinstance(text, str):
            raise ValueError("文本消息片段缺少 text 字段。")
        return {"type": INPUT_TEXT_TYPE, "text": text}

    if item_type in {"image_url", INPUT_IMAGE_TYPE}:
        return _build_image_input_item(item)

    raise ValueError(f"不支持的 AI 消息片段类型: {item_type}")


def _build_image_input_item(item: Dict[str, Any]) -> Dict[str, Any]:
    raw_image = item.get("image_url")
    if isinstance(raw_image, dict):
        image_url = raw_image.get("url")
    else:
        image_url = raw_image

    if not isinstance(image_url, str) or not image_url.strip():
        raise ValueError("图片消息片段缺少有效的 image_url。")

    return {
        "type": INPUT_IMAGE_TYPE,
        "image_url": image_url,
        "detail": item.get("detail", IMAGE_DETAIL_AUTO),
    }


def _extract_message_content_types(message: Dict[str, Any]) -> list[str]:
    content = message.get("content")
    if isinstance(content, str):
        return ["text"]
    if not isinstance(content, list):
        return [type(content).__name__]
    return [str(item.get("type")) for item in content if isinstance(item, dict)]


def _preview_error_value(value: Any, max_preview_chars: int) -> str | None:
    if value in (None, ""):
        return None

    if isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False)
    else:
        text = str(value)

    if len(text) > max_preview_chars:
        return f"{text[:max_preview_chars]}..."
    return text


def _get_response_text(response: Any) -> str | None:
    if response is None:
        return None
    try:
        return getattr(response, "text", None)
    except Exception:
        return None
