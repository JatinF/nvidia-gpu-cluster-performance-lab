# CPU image (Tier 1). For GPU nodes build FROM an NGC PyTorch image instead, e.g.
#   docker build --build-arg BASE=nvcr.io/nvidia/pytorch:<validated-tag> -t gpulab:gpu .
ARG BASE=python:3.12-slim
FROM node:20-slim AS dashboard
WORKDIR /dash
COPY dashboard/package.json dashboard/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY dashboard/ ./
RUN npm run build

FROM ${BASE}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 GPULAB_HOME=/app
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir . && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.2" numpy
COPY configs ./configs
COPY fixtures ./fixtures
COPY workloads ./workloads
COPY --from=dashboard /dash/dist ./dashboard/dist
RUN useradd -u 10001 -m gpulab && mkdir -p /app/results && chown -R gpulab /app/results
USER gpulab
EXPOSE 8080
ENTRYPOINT ["gpulab"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8080"]
