ARG BASE_IMAGE=public.ecr.aws/docker/library/python:3.11-slim@sha256:07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    CONTEST_SUBMISSION=contest_submission \
    ZHIXUN_BASELINES_ROOT=/opt/industrial \
    BASELINE_CPU_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

COPY bundle/wheels/ /opt/wheels/
RUN echo "666dbfb6ec68962c033a450943ded891bed2d54e6755e35e5835d63f4f6931d5  /opt/wheels/numpy-1.26.4-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl" | sha256sum -c - \
    && echo "39cb9c62e471b1bb3750066ecc3a3f3052b37751c7c3dfd0fd7e48900ed52982  /opt/wheels/scipy-1.15.3-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl" | sha256sum -c - \
    && python -m pip install --no-index --no-deps --no-cache-dir /opt/wheels/*.whl

# SDK 源码保持官方原样，训练和预测代码只放在独立选手目录。
COPY SDK/contest-harness-sdk-1.0.2/pyproject.toml /opt/contest-sdk/pyproject.toml
COPY SDK/contest-harness-sdk-1.0.2/README.md /opt/contest-sdk/README.md
COPY SDK/contest-harness-sdk-1.0.2/contest_harness/ /opt/contest-sdk/contest_harness/
RUN python -m pip install --no-index --no-deps --no-build-isolation /opt/contest-sdk

# 三份原始包在仓库中完整保留；镜像只取运行必需的未修改训练代码与配置。
COPY SDK/industrial_baselines/cpu-a-guide-20261110-v1/baselines/ /opt/industrial/cpu-a-guide-20261110-v1/baselines/
COPY SDK/industrial_baselines/cpu-b-rul-20261110-v1/baselines/ /opt/industrial/cpu-b-rul-20261110-v1/baselines/
COPY SDK/industrial_baselines/cpu-c-guide-20261110-v1/baselines/ /opt/industrial/cpu-c-guide-20261110-v1/baselines/
COPY SDK/submission/harness.py SDK/submission/contest_submission.py /app/
COPY SDK/submission/zhixun_sdk/ /app/zhixun_sdk/

WORKDIR /app
USER 65534:65534
ENTRYPOINT ["python3", "/app/harness.py"]
