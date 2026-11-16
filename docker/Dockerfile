ARG BASE_IMAGE=public.ecr.aws/docker/library/python:3.11-slim@sha256:07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535
FROM ${BASE_IMAGE}

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    BASELINE_CPU_THREADS=1

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY configs/ ./configs/
COPY bundle/ ./bundle/
RUN echo "666dbfb6ec68962c033a450943ded891bed2d54e6755e35e5835d63f4f6931d5  /app/bundle/wheels/numpy-1.26.4-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl" | sha256sum -c - \
    && echo "39cb9c62e471b1bb3750066ecc3a3f3052b37751c7c3dfd0fd7e48900ed52982  /app/bundle/wheels/scipy-1.15.3-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl" | sha256sum -c - \
    && python -m pip install --no-index --no-deps --no-cache-dir \
       /app/bundle/wheels/numpy-1.26.4-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl \
       /app/bundle/wheels/scipy-1.15.3-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl

ENTRYPOINT ["python", "-m", "zhixun_harness"]
