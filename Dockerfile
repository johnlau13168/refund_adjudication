FROM pytorch/pytorch:2.5.1-cuda11.8-cudnn9-runtime

WORKDIR /app

ENV USE_TORCHVISION=0

# Install system utilities and C compiler (gcc) required by PyTorch Triton
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies and remove mismatched torchvision
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    pip uninstall -y torchvision

# Copy application code and Vue component
COPY app.py .
COPY qa_panel.vue .

# Create persistent directories for ChromaDB, LoRA adapters, and merged models
RUN mkdir -p /app/refund-chroma-db /app/refund-student-lora /app/refund-student-standalone

EXPOSE 8089

CMD ["python", "app.py"]
