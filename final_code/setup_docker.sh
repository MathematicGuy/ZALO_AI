#!/bin/bash

set -e

echo "=========================================="
echo "Setup Docker Environment for Ubuntu WSL"
echo "=========================================="

# Kiểm tra hệ điều hành
if [[ ! -f /etc/os-release ]]; then
    echo "Cannot detect Linux OS"
    exit 1
fi

source /etc/os-release
echo "OS: $NAME $VERSION"

# Kiểm tra WSL
if grep -qi microsoft /proc/version; then
    echo "Running on WSL"
    IS_WSL=true
else
    echo "Running on Ubuntu native"
    IS_WSL=false
fi

# Step 1: Update system
echo ""
echo "Step 1: Updating system packages..."
sudo apt-get update && sudo apt-get upgrade -y

# Step 2: Install Docker
echo ""
echo "Step 2: Installing Docker..."
sudo apt-get install -y \
    apt-transport-https \
    ca-certificates \
    curl \
    gnupg \
    lsb-release

curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /usr/share/keyrings/docker-archive-keyring.gpg

echo \
  "deb [arch=amd64 signed-by=/usr/share/keyrings/docker-archive-keyring.gpg] https://download.docker.com/linux/ubuntu \
  $(lsb_release -cs) stable" | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin

# Step 3: Configure Docker without sudo
echo ""
echo "Step 3: Configuring Docker to run without sudo..."
sudo groupadd docker 2>/dev/null || true
sudo usermod -aG docker $USER

# Step 4: Check NVIDIA driver
echo ""
echo "Step 4: Checking NVIDIA driver..."
if command -v nvidia-smi &> /dev/null; then
    echo "NVIDIA driver found:"
    nvidia-smi --query-gpu=driver_version --format=csv,noheader
else
    echo "Installing NVIDIA driver 535..."
    sudo apt-get install -y nvidia-driver-535
    echo "Please reboot your system for driver changes to take effect:"
    echo "    sudo reboot"
fi

# Step 5: Install NVIDIA Container Toolkit
echo ""
echo "Step 5: Installing NVIDIA Container Toolkit..."
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)

curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit

# Configure Docker to use NVIDIA runtime
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker || sudo service docker restart

echo "NVIDIA Container Toolkit installed successfully"

# Step 6: Verify installations
echo ""
echo "Step 6: Verifying installations..."
echo -n "Docker: "
docker --version && echo "OK" || echo "FAILED"

echo -n "Docker Compose: "
docker compose version && echo "OK" || echo "FAILED"

echo -n "NVIDIA GPU: "
nvidia-smi -L 2>/dev/null | head -1 && echo "OK" || echo "FAILED"

# Step 7: Test nvidia-docker
echo ""
echo "Step 7: Testing NVIDIA Docker runtime..."
if docker run --rm --gpus all nvidia/cuda:12.2.0-base-ubuntu22.04 nvidia-smi > /dev/null 2>&1; then
    echo "NVIDIA Docker runtime is working correctly"
else
    echo "NVIDIA Docker runtime test failed"
    echo "Try restarting Docker: sudo systemctl restart docker"
fi

echo ""
echo "=========================================="
echo "Setup completed successfully!"
echo "=========================================="
echo ""
echo "Important:"
echo "1. Apply docker group permissions:"
echo "   newgrp docker"
echo ""
echo "Next Steps:"
echo "1. Build Docker image:"
echo "   bash build_docker.sh"
echo ""
echo "2. Start container:"
echo "   docker-compose up -d"
echo "   docker exec -it zac2025 bash"
