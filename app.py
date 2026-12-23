#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI 數位暗房 — 雲端部署 WSGI 入口 (Render / Railway / Gunicorn)
"""

import os
from flask import Flask, jsonify, render_template_string, request

from ai_film_darkroom import (
    AIDigitalDarkroomPipeline,
    WEB_DEMO_HTML,
    _handle_blind_test_payload,
    _handle_develop_payload,
    encode_rgb_to_base64_jpeg,
    generate_synthetic_test_scene,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 最大允許上傳 25MB 照片

# 啟動時預先初始化管線與預設測試場景，減少每次請求的延遲
pipeline = AIDigitalDarkroomPipeline()
sample_rgb = generate_synthetic_test_scene(width=720, height=480)
sample_b64 = encode_rgb_to_base64_jpeg(sample_rgb)


@app.route("/")
def index():
    return render_template_string(WEB_DEMO_HTML)


@app.route("/health")
def health():
    """供 Render 健康檢查與 UptimeRobot 定時喚醒使用的輕量端點"""
    return jsonify({"status": "ok"}), 200


@app.route("/api/develop", methods=["GET", "POST"])
def api_develop():
    try:
        if request.method == "POST":
            payload = request.get_json(silent=True) or {}
        else:
            payload = {
                "profile": request.args.get("profile", "portra_400"),
                "grain": request.args.get("grain", 1.0),
                "halation": request.args.get("halation", 1.0),
                "vignette": request.args.get("vignette", "true").lower() == "true",
            }
        return jsonify(_handle_develop_payload(pipeline, sample_rgb, sample_b64, payload))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/blind_test", methods=["POST"])
def api_blind_test():
    try:
        payload = request.get_json(silent=True) or {}
        return jsonify(_handle_blind_test_payload(pipeline, sample_rgb, sample_b64, payload))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8501))
    app.run(host="0.0.0.0", port=port, debug=False)
