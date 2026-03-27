#!/usr/bin/env python3
import os
import requests

base_path = "/home/fisher-3090/server/smt-aoi-recheck/data/resources/2026-03-27/101000000849-T-V01_Bot_U48"
images = []

for f in sorted(os.listdir(base_path)):
    if f.endswith((".jpg", ".jpeg", ".png", ".bmp")):
        label = "OK" if "_OK." in f else "NG" if "_NG." in f else None
        if label:
            images.append({"path": os.path.join(base_path, f), "label": label})

print(f"Total: {len(images)}, OK: {sum(1 for i in images if i['label']=='OK')}, NG: {sum(1 for i in images if i['label']=='NG')}")

# 发送导入请求
resp = requests.post(
    "http://127.0.0.1:10000/api/images/import",
    json={
        "model_id": 2,
        "batch_id": "2026-03-27/101000000849-T-V01_Bot_U48",
        "images": images
    }
)
print(f"Import response: {resp.status_code}")
print(resp.json())
