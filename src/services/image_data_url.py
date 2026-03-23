"""图片转 data URL 的辅助逻辑。"""

from __future__ import annotations

import base64
import imghdr
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, Optional

from PIL import Image, UnidentifiedImageError


PILLOW_FORMAT_TO_MIME = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
    "GIF": "image/gif",
    "BMP": "image/bmp",
    "TIFF": "image/tiff",
}

IMGHDR_FORMAT_TO_MIME = {
    "jpeg": "image/jpeg",
    "png": "image/png",
    "webp": "image/webp",
    "gif": "image/gif",
    "bmp": "image/bmp",
    "tiff": "image/tiff",
    "rgb": "image/x-rgb",
    "pbm": "image/x-portable-bitmap",
    "pgm": "image/x-portable-graymap",
    "ppm": "image/x-portable-pixmap",
    "rast": "image/cmu-raster",
    "xbm": "image/x-xbitmap",
}

UNSUPPORTED_IMAGE_EXTENSIONS = {".heic", ".heif"}
CONVERTED_JPEG_SUFFIX = ".converted.jpg"


def _log(logger: Optional[Callable[[str], None]], message: str) -> None:
    if logger is not None:
        logger(message)


def detect_image_mime_type(image_path: str) -> Optional[str]:
    """尽量根据真实文件内容判断 MIME 类型，避免仅凭扩展名误判。"""
    extension = Path(image_path).suffix.lower()
    if extension in UNSUPPORTED_IMAGE_EXTENSIONS:
        return None

    try:
        with Image.open(image_path) as image:
            image_format = (image.format or "").upper()
        mime_type = PILLOW_FORMAT_TO_MIME.get(image_format)
        if mime_type:
            return mime_type
    except (UnidentifiedImageError, OSError, ValueError):
        pass

    detected_format = imghdr.what(image_path)
    if detected_format:
        return IMGHDR_FORMAT_TO_MIME.get(detected_format)

    return None


def get_converted_jpeg_path(image_path: str) -> str:
    path = Path(image_path)
    return str(path.with_name(f"{path.stem}{CONVERTED_JPEG_SUFFIX}"))


def _build_external_converter_commands(
    image_path: str,
    output_path: str,
) -> list[list[str]]:
    commands: list[list[str]] = []

    if sys.platform == "darwin":
        sips_path = shutil.which("sips")
        if sips_path:
            commands.append([sips_path, "-s", "format", "jpeg", image_path, "--out", output_path])

    magick_path = shutil.which("magick")
    if magick_path:
        commands.append([magick_path, image_path, output_path])

    convert_path = shutil.which("convert")
    if convert_path:
        commands.append([convert_path, image_path, output_path])

    heif_convert_path = shutil.which("heif-convert")
    if heif_convert_path:
        commands.append([heif_convert_path, image_path, output_path])

    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        commands.append([ffmpeg_path, "-y", "-i", image_path, output_path])

    return commands


def convert_heic_to_jpeg(
    image_path: str,
    *,
    logger: Optional[Callable[[str], None]] = None,
) -> Optional[str]:
    """将 HEIC/HEIF 图片转成 JPEG。

    优先复用已存在的转换结果；在 macOS 上优先尝试系统自带的 sips。
    """
    extension = Path(image_path).suffix.lower()
    if extension not in UNSUPPORTED_IMAGE_EXTENSIONS:
        return None

    output_path = get_converted_jpeg_path(image_path)
    if os.path.exists(output_path):
        cached_mime_type = detect_image_mime_type(output_path)
        if cached_mime_type == "image/jpeg" and os.path.getmtime(output_path) >= os.path.getmtime(image_path):
            return output_path

    try:
        with Image.open(image_path) as image:
            converted = image.convert("RGB")
            converted.save(output_path, format="JPEG", quality=95)
        _log(logger, f"已自动将 HEIC 图片转为 JPEG: {image_path} -> {output_path}")
        return output_path
    except (UnidentifiedImageError, OSError, ValueError):
        pass

    for command in _build_external_converter_commands(image_path, output_path):
        try:
            subprocess.run(
                command,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            if detect_image_mime_type(output_path) == "image/jpeg":
                _log(
                    logger,
                    f"已自动将 HEIC 图片转为 JPEG({Path(command[0]).name}): {image_path} -> {output_path}",
                )
                return output_path
            if os.path.exists(output_path):
                os.remove(output_path)
        except Exception:
            if os.path.exists(output_path):
                try:
                    os.remove(output_path)
                except OSError:
                    pass

    _log(logger, f"图片格式 {extension or 'unknown'} 自动转 JPEG 失败，已跳过: {image_path}")
    return None


def prepare_image_path_for_ai(
    image_path: str,
    *,
    logger: Optional[Callable[[str], None]] = None,
) -> Optional[str]:
    if not image_path or not os.path.exists(image_path):
        return None

    extension = Path(image_path).suffix.lower()
    if extension in UNSUPPORTED_IMAGE_EXTENSIONS:
        return convert_heic_to_jpeg(image_path, logger=logger)
    return image_path


def build_image_data_url(
    image_path: str,
    *,
    logger: Optional[Callable[[str], None]] = None,
) -> Optional[str]:
    """将本地图片安全编码成 data URL。

    仅在能识别出真实格式时才返回，避免把 HEIC/损坏图片伪装成 JPEG 发送给上游。
    """
    prepared_image_path = prepare_image_path_for_ai(image_path, logger=logger)
    if prepared_image_path is None:
        return None

    mime_type = detect_image_mime_type(prepared_image_path)
    if mime_type is None:
        extension = Path(prepared_image_path).suffix.lower()
        if extension in UNSUPPORTED_IMAGE_EXTENSIONS:
            _log(
                logger,
                f"图片格式 {extension or 'unknown'} 当前不受支持，已跳过: {prepared_image_path}",
            )
        else:
            _log(
                logger,
                f"无法识别图片真实格式，已跳过该图片: {prepared_image_path}",
            )
        return None

    try:
        with open(prepared_image_path, "rb") as image_file:
            encoded = base64.b64encode(image_file.read()).decode("utf-8")
        return f"data:{mime_type};base64,{encoded}"
    except Exception as exc:  # pragma: no cover - 极低概率的 IO 异常
        _log(logger, f"编码图片失败: {exc}")
        return None
