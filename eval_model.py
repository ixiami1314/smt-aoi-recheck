import requests
import os

# 配置
BASE_DIR = "/data/resources/2026-03-27/101000000849-T-V01_Bot_U48"
API_URL = "http://localhost:8100/api/infer/batch"
MODEL_ID = 2

# 获取测试图片
files = os.listdir(BASE_DIR)
ok_files = [f for f in files if f.endswith("_NG_OK.jpg")]
ng_files = [f for f in files if f.endswith("_NG_NG.jpg")]

print(f"测试集: {len(ok_files)} OK, {len(ng_files)} NG")

# 批量推理
image_paths = [os.path.join(BASE_DIR, f) for f in ok_files + ng_files]
resp = requests.post(API_URL, json={"model_id": MODEL_ID, "image_paths": image_paths})
data = resp.json()

# 统计准确率
correct = 0
total = 0
tp = fp = 0  # true positive
tn = 0  # true negative
fp = 0  # false positive (pred OK, actual NG)
fn = 0  # false negative (pred NG, actual OK)

for res in data["results"]:
    if "error" in res:
        print(f"Error: {res.get('image')} - {res['error']}")
        continue

    img = res["image"]
    pred = res["prediction"]
    conf = res["confidence"]

    # 获取真实标签
    actual = "OK" if "_NG_OK" in img else "NG"

    is_correct = pred == actual
    correct += is_correct
    total += 1

    # 统计混淆矩阵
    if pred == "OK" and actual == "OK":
        tp += 1
    elif pred == "NG" and actual == "NG":
        tn += 1
    elif pred == "OK" and actual == "NG":
        fp += 1
    else:
        fn += 1

    status = "OK" if is_correct else "FAIL"
    print(f"[{status}] {img}: pred={pred} ({conf:.1%}) actual={actual}")

print(f"\n===== 评估结果 =====")
print(f"准确率: {correct}/{total} = {correct/total*100:.1f}%")
print(f"\n混淆矩阵:")
print(f"              预测OK  预测NG")
print(f"实际OK        {tp:5d}      {fn:5d}")
print(f"实际NG        {fp:5d}      {tn:5d}")

if total > 0:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    print(f"\n精确率(Precision): {precision:.1%}")
    print(f"召回率(Recall): {recall:.1%}")
