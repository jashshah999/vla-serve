FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY vlaserve/ ./vlaserve/

RUN pip install --no-cache-dir -e ".[all]"

EXPOSE 50051 50052

ENTRYPOINT ["vla-serve"]
CMD ["serve", "--host", "0.0.0.0", "--port", "50051"]
