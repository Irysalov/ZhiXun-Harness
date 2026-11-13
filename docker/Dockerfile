FROM public.ecr.aws/docker/library/python:3.11-slim@sha256:07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    BASELINE_CPU_THREADS=1

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY configs/ ./configs/
RUN python -m pip install --no-cache-dir .

ENTRYPOINT ["python", "-m", "zhixun_harness"]
