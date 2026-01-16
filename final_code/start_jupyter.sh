#!/bin/bash

# start_jupyter.sh
# Script để khởi động Jupyter Notebook server theo hướng dẫn Zalo AI Challenge 2025
# Tuân thủ các yêu cầu từ guidebook ZAC2025 RoadBuddy Docker

set -e  # Exit on error

# Cấu hình
JUPYTER_PORT="${JUPYTER_PORT:-8888}"
NOTEBOOK_DIR="${NOTEBOOK_DIR:-/code}"
IP_ADDRESS="${IP_ADDRESS:-0.0.0.0}"

# Thiết lập biến môi trường
export JUPYTER_ENABLE_LAB=yes

echo "=========================================="
echo "Starting Jupyter Notebook Server"
echo "ZAC2025 RoadBuddy Challenge"
echo "=========================================="
echo "IP Address: $IP_ADDRESS"
echo "Port: $JUPYTER_PORT"
echo "Notebook Directory: $NOTEBOOK_DIR"
echo ""

# Kiểm tra Jupyter đã được cài đặt
if ! command -v jupyter &> /dev/null; then
    echo "Error: Jupyter is not installed"
    exit 1
fi

# Tạo thư mục nếu chưa tồn tại
mkdir -p "$NOTEBOOK_DIR"

# Tạo thư mục data nếu chưa tồn tại
mkdir -p "$NOTEBOOK_DIR/data"

# Tạo file cấu hình Jupyter
mkdir -p ~/.jupyter
cat > ~/.jupyter/jupyter_notebook_config.py << EOF
# Jupyter Notebook Configuration for ZAC2025 Challenge
c.NotebookApp.ip = '0.0.0.0'
c.NotebookApp.port = 8888
c.NotebookApp.open_browser = False
c.NotebookApp.allow_root = True
c.NotebookApp.token = ''
c.NotebookApp.password = ''
c.NotebookApp.notebook_dir = '/code'
c.NotebookApp.allow_origin = '*'
c.NotebookApp.disable_check_xsrf = True
EOF

echo "Jupyter configuration created"
echo ""
echo "Starting Jupyter Notebook..."
echo "Access at: http://localhost:$JUPYTER_PORT"
echo ""

# Khởi động Jupyter Notebook
# --ip=0.0.0.0: Cho phép truy cập từ bên ngoài container
# --port=8888: Port theo hướng dẫn challenge
# --no-browser: Không mở browser tự động
# --allow-root: Cho phép chạy với quyền root (cần thiết trong Docker)
# --notebook-dir=/code: Thư mục làm việc
# --NotebookApp.token='': Không yêu cầu token (theo guidebook ZAC2025)
# --NotebookApp.password='': Không yêu cầu password (để dễ truy cập)
exec jupyter notebook \
    --ip="$IP_ADDRESS" \
    --port="$JUPYTER_PORT" \
    --no-browser \
    --allow-root \
    --notebook-dir="$NOTEBOOK_DIR" \
    --NotebookApp.token='' \
    --NotebookApp.password=''
