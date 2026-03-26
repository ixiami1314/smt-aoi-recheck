import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


class TestHealthAPI:
    """健康检查API测试"""

    def test_health_check(self):
        """测试健康检查"""
        response = client.get("/api/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "version" in data

    def test_gpu_status(self):
        """测试GPU状态"""
        response = client.get("/api/system/gpu")
        assert response.status_code == 200
        data = response.json()
        assert "cuda_available" in data


class TestDataAPI:
    """数据API测试"""

    def test_list_images(self):
        """测试图片列表"""
        response = client.get("/api/data/images")
        assert response.status_code == 200
        data = response.json()
        assert "total" in data
        assert "items" in data


class TestSimilarityAPI:
    """相似度API测试"""

    def test_extract_missing_image(self):
        """测试提取不存在图片的特征"""
        response = client.post(
            "/api/similarity/extract",
            json={"image_id": 999999}
        )
        assert response.status_code == 404


class TestTrainAPI:
    """训练API测试"""

    def test_get_status_missing_task(self):
        """测试获取不存在任务的状态"""
        response = client.get("/api/train/status/notexist")
        assert response.status_code == 404


class TestInferAPI:
    """推理API测试"""

    def test_list_models(self):
        """测试列出模型"""
        response = client.get("/api/infer/models")
        assert response.status_code == 200
        assert isinstance(response.json(), list)

    def test_get_missing_model(self):
        """测试获取不存在的模型"""
        response = client.get("/api/infer/models/point/P999")
        assert response.status_code == 404
