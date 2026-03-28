#!/bin/bash
# 启动SMT AOI复检服务

BASE_DIR="/home/fisher-3090/server/smt-aoi-recheck"
DATA_DIR="${BASE_DIR}/data"

cd ${BASE_DIR}
source .venv/bin/activate

export DATA_DIR="${DATA_DIR}"
export DATABASE_URL="sqlite+aiosqlite:////${DATA_DIR}/metadata_new.db"
export BASE_MODELS_DIR="${DATA_DIR}/base-models"
export MODELS_DIR="${DATA_DIR}/models"
export LOG_DIR="${DATA_DIR}/logs"

# 创建必要目录
mkdir -p ${BASE_MODELS_DIR} ${MODELS_DIR} ${LOG_DIR}

# 启动服务
python -m uvicorn app.main:app --host 0.0.0.0 --port 10000
