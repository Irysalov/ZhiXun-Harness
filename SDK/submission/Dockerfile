ARG BASE_IMAGE=public.ecr.aws/docker/library/python:3.11-slim@sha256:07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    CONTEST_SUBMISSION=contest_submission \
    BASELINE_CPU_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    ZHIXUN_RELEASE_PROFILE=1 \
    ZHIXUN_C_TRAIN_POLICY=standard \
    ZHIXUN_C_CAUSAL_SMOOTHING=on \
    ZHIXUN_STAGED_DECISION=A \
    ZHIXUN_GATE_REVIEW=AC

# B 使用十点因果输入、随机初始化的 32 通道单层 CNN。
# C 使用正常候选训练与门控；UKF 扩展只在合法训练池上拟合。
ENV ZHIXUN_B_SEQUENCE_LENGTH=10 \
    ZHIXUN_B_CNN_MODE=single \
    ZHIXUN_B_CNN_INITIALIZATION=fresh \
    ZHIXUN_B_SINGLE_ARCHITECTURE=3x32-mean-12 \
    ZHIXUN_B_FIXED_NORMALIZATION_BLEND=1 \
    ZHIXUN_B_MAX_EPOCHS=500 \
    ZHIXUN_B_RECENT_GATE_POLICY=off

COPY bundle/wheels/ /tmp/wheels/
RUN echo "666dbfb6ec68962c033a450943ded891bed2d54e6755e35e5835d63f4f6931d5  /tmp/wheels/numpy-1.26.4-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl" | sha256sum -c - \
    && echo "39cb9c62e471b1bb3750066ecc3a3f3052b37751c7c3dfd0fd7e48900ed52982  /tmp/wheels/scipy-1.15.3-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl" | sha256sum -c - \
    && echo "f8b0ccd4a902836493e026c03256e8b206656f91fbcc4fde28c57a5b752561f1  /tmp/wheels/scikit_learn-1.5.2-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl" | sha256sum -c - \
    && echo "06d478d5674cbc267e7496a410ee875abd68e4340feff4490bcb7afb88060ae6  /tmp/wheels/joblib-1.4.2-py3-none-any.whl" | sha256sum -c - \
    && echo "f1b49c82704d50f13ffae019c727b0fa4f6791a58f48f06a09c45face1be66da  /tmp/wheels/threadpoolctl-3.8.0-py3-none-any.whl" | sha256sum -c - \
    && python -m pip install --no-index --find-links=/tmp/wheels --no-cache-dir \
       numpy==1.26.4 scipy==1.15.3 scikit-learn==1.5.2 joblib==1.4.2 threadpoolctl==3.8.0 swanlab==0.10.6 \
    && python -m pip check \
    && rm -r /tmp/wheels

# SDK 源码保持官方原样，训练和预测代码只放在独立选手目录。
COPY SDK/contest-harness-sdk-1.0.5/pyproject.toml /tmp/contest-sdk/pyproject.toml
COPY SDK/contest-harness-sdk-1.0.5/README.md /tmp/contest-sdk/README.md
COPY SDK/contest-harness-sdk-1.0.5/contest_harness/ /tmp/contest-sdk/contest_harness/
RUN python -m pip install --no-index --no-deps --no-build-isolation --no-cache-dir /tmp/contest-sdk \
    && rm -r /tmp/contest-sdk

# 只把选手训练与预测所需脚本放进 /app；父检查点和公开数据由平台挂载。
COPY SDK/submission/industrial_models/ /app/industrial_models/
COPY SDK/submission/harness.py SDK/submission/contest_submission.py /app/
COPY SDK/submission/zhixun_sdk/ /app/zhixun_sdk/
WORKDIR /app
USER 65534:65534
RUN python3 /app/harness.py describe
RUN python3 -c "from contest_harness import SDK_VERSION; assert SDK_VERSION == '1.0.5'"
RUN python3 -c "from contest_submission import predict; from zhixun_sdk.industrial import predict_one, predict_rows, original_modules; assert all(map(callable, (predict, predict_one, predict_rows))); [original_modules(task) for task in ('A', 'B', 'C')]"
RUN python3 -c "from pathlib import Path; from zhixun_sdk.industrial import bearing_history_module; assert callable(bearing_history_module().HistoryPredictor); excluded=('zhixun_sdk/c_lstm.py', 'zhixun_sdk/bearing_paper_first.py', 'industrial_models/cpu-c-guide-20261110-v1/baselines/fpt_labels.py'); assert all(not Path('/app', name).exists() for name in excluded), excluded"

ENTRYPOINT ["python3", "/app/harness.py"]
