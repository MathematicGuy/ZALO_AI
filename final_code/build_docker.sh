#!/bin/bash

# build_docker.sh
# Script để build Docker image cho Zalo AI Challenge 2025

set -e  # Exit on error

echo "=========================================="
echo "Building Docker Image for ZAC2025"
echo "=========================================="

# Kiểm tra Docker
if ! command -v docker &> /dev/null; then
    echo "❌ Docker không được cài đặt. Vui lòng cài đặt Docker trước."
    exit 1
fi

# Kiểm tra NVIDIA Docker runtime
echo "Checking NVIDIA Docker runtime..."
if docker run --rm --gpus all nvidia/cuda:12.2.0-base-ubuntu22.04 nvidia-smi &> /dev/null; then
    echo "✓ NVIDIA Docker runtime hoạt động bình thường"
else
    echo "⚠️  Cảnh báo: NVIDIA Docker runtime có thể chưa được cài đặt đúng cách."
    echo "   Vui lòng cài đặt nvidia-container-toolkit nếu cần GPU."
    echo "   Chạy: ./setup_docker.sh"
fi

# Build image
echo ""
echo "Building Docker image with CUDA 12.2..."
docker build -t zac2025:latest -f Dockerfile .

# Kiểm tra build thành công
if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✓ Build thành công!"
    echo "=========================================="
    echo ""
    echo "Để chạy container:"
    echo "  docker-compose up -d"
    echo ""
    echo "Hoặc:"
    echo "  docker run -it --gpus all -v \$(pwd):/code zac2025:latest"
    echo ""
    echo "Để vào container:"
    echo "  docker exec -it zac2025 bash"
else
    echo ""
    echo "❌ Build thất bại!"
    exit 1
fi
