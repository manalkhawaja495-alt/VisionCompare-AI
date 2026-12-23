FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 VISION_THREADS=2 HF_HOME=/tmp/huggingface
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.16.0 torchvision==0.29.2 && pip install --no-cache-dir -r requirements.txt
COPY model.py app.py ./
COPY weights ./weights
COPY frontend ./frontend
COPY results ./results
RUN useradd -m -u 1000 appuser && chown -R appuser /app
USER appuser
EXPOSE 7860
CMD ["python","-m","uvicorn","app:app","--host","0.0.0.0","--port","7860"]
