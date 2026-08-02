FROM python:3.11-slim

WORKDIR /app

# 系统依赖（部分 wheel 需要编译）
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gcc && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

# 通过环境变量注入：API_HOST/API_PORT/DASHSCOPE_API_KEY/WECHAT_APPID/WECHAT_SECRET
CMD ["python", "api_server.py"]
