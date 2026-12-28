# Cross-platform reproducible environment for risc5-ternary-slm-codesign (Phase 6A)
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    make \
    python3 \
    python3-venv \
    python3-pip \
    git \
    curl \
    ca-certificates \
    iverilog \
    verilator \
    yosys \
    nextpnr-ecp5 \
    && rm -rf /var/lib/apt/lists/*

# Optional: OpenROAD / OpenSTA are not in default Ubuntu 24.04 apt repos;
# install via OpenROAD-flow-scripts or Docker image if running ASIC Stage (Phase 6D).

WORKDIR /workspace
COPY . /workspace

RUN python3 -m venv .venv \
    && .venv/bin/pip install --no-cache-dir --upgrade pip \
    && .venv/bin/pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && .venv/bin/pip install --no-cache-dir numpy tokenizers pyyaml

# Default container check: run fast static + dynamic validation
CMD ["bash", "validate.sh"]
