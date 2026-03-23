from pathlib import Path

from PIL import Image

import src.services.image_data_url as image_data_url


def test_prepare_image_path_for_ai_converts_heic_via_sips(monkeypatch, tmp_path):
    source_path = tmp_path / "sample.heic"
    source_path.write_bytes(b"fake-heic")
    converted_path = Path(image_data_url.get_converted_jpeg_path(str(source_path)))
    log_messages = []

    def fake_run(cmd, check, stdout, stderr, text):
        assert cmd[0] == "/usr/bin/sips"
        assert cmd[-1] == str(converted_path)
        Image.new("RGB", (1, 1), color="blue").save(converted_path, format="JPEG")

    monkeypatch.setattr(image_data_url.sys, "platform", "darwin", raising=False)
    monkeypatch.setattr(image_data_url.shutil, "which", lambda name: "/usr/bin/sips" if name == "sips" else None)
    monkeypatch.setattr(image_data_url.subprocess, "run", fake_run)

    prepared_path = image_data_url.prepare_image_path_for_ai(
        str(source_path),
        logger=log_messages.append,
    )

    assert prepared_path == str(converted_path)
    assert converted_path.exists()
    assert any("自动将 HEIC 图片转为 JPEG" in message for message in log_messages)


def test_prepare_image_path_for_ai_converts_heic_via_magick_on_linux(monkeypatch, tmp_path):
    source_path = tmp_path / "sample.heic"
    source_path.write_bytes(b"fake-heic")
    converted_path = Path(image_data_url.get_converted_jpeg_path(str(source_path)))
    log_messages = []

    def fake_which(name):
        if name == "magick":
            return "/usr/bin/magick"
        return None

    def fake_run(cmd, check, stdout, stderr, text):
        assert cmd[0] == "/usr/bin/magick"
        assert cmd[1] == str(source_path)
        assert cmd[2] == str(converted_path)
        Image.new("RGB", (1, 1), color="yellow").save(converted_path, format="JPEG")

    monkeypatch.setattr(image_data_url.sys, "platform", "linux", raising=False)
    monkeypatch.setattr(image_data_url.shutil, "which", fake_which)
    monkeypatch.setattr(image_data_url.subprocess, "run", fake_run)

    prepared_path = image_data_url.prepare_image_path_for_ai(
        str(source_path),
        logger=log_messages.append,
    )

    assert prepared_path == str(converted_path)
    assert converted_path.exists()
    assert any("magick" in message for message in log_messages)


def test_build_image_data_url_reads_converted_heic_as_jpeg(monkeypatch, tmp_path):
    source_path = tmp_path / "sample.heic"
    source_path.write_bytes(b"fake-heic")
    converted_path = tmp_path / "sample.converted.jpg"
    Image.new("RGB", (1, 1), color="green").save(converted_path, format="JPEG")

    monkeypatch.setattr(
        image_data_url,
        "convert_heic_to_jpeg",
        lambda _path, logger=None: str(converted_path),
    )

    data_url = image_data_url.build_image_data_url(str(source_path))

    assert data_url is not None
    assert data_url.startswith("data:image/jpeg;base64,")


def test_prepare_image_path_for_ai_returns_none_when_heic_conversion_fails(
    monkeypatch, tmp_path
):
    source_path = tmp_path / "sample.heic"
    source_path.write_bytes(b"fake-heic")
    log_messages = []

    monkeypatch.setattr(image_data_url.sys, "platform", "linux", raising=False)
    monkeypatch.setattr(image_data_url.shutil, "which", lambda _name: None)

    prepared_path = image_data_url.prepare_image_path_for_ai(
        str(source_path),
        logger=log_messages.append,
    )

    assert prepared_path is None
    assert any("自动转 JPEG 失败" in message for message in log_messages)
