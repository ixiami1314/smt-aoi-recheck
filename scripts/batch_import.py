#!/usr/bin/env python3
"""批量导入图片"""
import os
import requests
import json

BASE_URL = "http://127.0.0.1:10000"
base_path = "/home/fisher-3090/server/smt-aoi-recheck/data/resources/2026-03-27/101000000849-T-V01_Bot_U48"
images = []

for f in sorted(os.listdir(base_path)):
    if f.endswith((".jpg", ".jpeg", ".png", ".bmp")):
        label = "OK" if "_OK." in f else "NG" if "_NG." in f else None
        if label:
            images.append({"path": os.path.join(base_path, f), "label": label})

print(f"Total: {len(images)}, OK: {sum(1 for i in images if i['label']=='OK')}, NG: {sum(1 for i in images if i['label']=='NG')}")

# 分批导入，每批200张
batch_size = 200
for i in range(0, len(images), batch_size):
    batch = images[i:i+batch_size]
    resp = requests.post(
        f"{BASE_URL}/api/images/import",
        json={
            "model_id": 1,
            "batch_id": "2026-03-27/101000000849-T-V01_Bot_U48",
            "images": batch
        }
    )
    print(f"Batch {i//batch_size + 1}: {resp.status_code} - {resp.json()}")
