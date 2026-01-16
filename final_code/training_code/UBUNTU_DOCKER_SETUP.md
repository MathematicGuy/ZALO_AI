# Complete Docker Setup Guide for Ubuntu with CUDA 12.2

## Step 1: Install Docker

### 1.1 Remove old Docker versions
```bash
sudo apt-get remove docker docker-engine docker.io containerd runc
```

### 1.2 Install Docker using official repository
```bash
# Update package index
sudo apt-get update

# Install packages to allow apt to use a repository over HTTPS
sudo apt-get install -y \
    apt-transport-https \
    ca-certificates \
    curl \
    gnupg \
    lsb-release

# Add Docker's official GPG key
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /usr/share/keyrings/docker-archive-keyring.gpg

# Set up the stable repository
echo \
  "deb [arch=amd64 signed-by=/usr/share/keyrings/docker-archive-keyring.gpg] https://download.docker.com/linux/ubuntu \
  $(lsb_release -cs) stable" | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

# Install Docker CE
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
```

### 1.3 Verify Docker installation
```bash
docker --version
sudo docker run hello-world
```

### 1.4 Run Docker without sudo (optional but recommended)
```bash
# Create docker group (usually exists)
sudo groupadd docker

# Add your user to the docker group
sudo usermod -aG docker $USER

# Apply new group membership (pick one):
newgrp docker
# OR logout and login again

# Verify (should work without sudo)
docker run hello-world
```

---

## Step 2: Install NVIDIA GPU Driver

### 2.1 Check current GPU
```bash
lspci | grep -i nvidia
```

### 2.2 Install NVIDIA GPU Driver (535.86.10 - required version)
```bash
# Update package list
sudo apt-get update

# Install build essentials
sudo apt-get install -y build-essential

# Download driver 535.86.10
wget https://download.nvidia.com/XFree86/Linux-x86_64/535.86.10/NVIDIA-Linux-x86_64-535.86.10.run

# Stop X server (if running)
sudo systemctl set-default multi-user.target
sudo reboot

# After reboot, run the installer
sudo bash NVIDIA-Linux-x86_64-535.86.10.run
# Accept the license and follow prompts

# Verify installation
nvidia-smi
# Should show Driver Version: 535.86.10
```

### 2.3 Alternative: Install via package manager
```bash
# Add NVIDIA repository
sudo apt-key adv --fetch-keys http://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/3bf863cc.pub
sudo add-apt-repository "deb http://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/ /"

# Install CUDA driver
sudo apt-get update
sudo apt-get install -y cuda-drivers-535

# Verify
nvidia-smi
```

---

## Step 3: Install NVIDIA Container Toolkit

### 3.1 Install nvidia-docker
```bash
# Add NVIDIA Container Toolkit repository
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)

curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -

curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
  sudo tee /etc/apt/sources.list.d/nvidia-docker.list

# Update package index
sudo apt-get update

# Install NVIDIA Container Toolkit
sudo apt-get install -y nvidia-container-toolkit

# Restart Docker daemon
sudo systemctl restart docker
```

### 3.2 Verify nvidia-docker installation
```bash
docker run --rm --gpus all nvidia/cuda:12.2.0-devel-ubuntu22.04 nvidia-smi
# Should display GPU information without errors
```

---

## Step 4: Install Docker Compose (Latest Version)

```bash
# Download latest docker-compose
sudo curl -L "https://github.com/docker/compose/releases/download/v2.20.2/docker-compose-$(uname -s)-$(uname -m)" -o /usr/local/bin/docker-compose

# Make it executable
sudo chmod +x /usr/local/bin/docker-compose

# Verify installation
docker-compose --version
```

---

## Step 5: Clone/Prepare Your Code

```bash
# Clone or navigate to your project
cd /path/to/your/final_code

# Verify files are present
ls -la
# Should show: Dockerfile, docker-compose.yml, requirements.txt, etc.

# Make build script executable
chmod +x build_docker.sh
```

---

## Step 6: Build Docker Image

### Option A: Using build script
```bash
bash build_docker.sh
```

### Option B: Using docker-compose
```bash
docker-compose build
```

### Option C: Using docker command directly
```bash
docker build -t zac2025:latest -f Dockerfile .
```

**Expected output:**
```
Step 1/11 : FROM nvidia/cuda:12.2.0-devel-ubuntu22.04
Step 2/11 : ENV DEBIAN_FRONTEND=noninteractive
...
Successfully built abc123def456
Successfully tagged zac2025:latest
```

---

## Step 7: Run Docker Container

### Option A: Using docker-compose (recommended)
```bash
# Start container in background
docker-compose up -d

# Enter container shell
docker-compose exec zac2025 bash

# Stop container
docker-compose down
```

### Option B: Using docker command
```bash
# Run container interactively
docker run --gpus all -it --rm \
  -v $(pwd):/code \
  -v $(pwd)/data:/code/data \
  -v $(pwd)/result:/code/result \
  zac2025:latest

# Or with detached mode
docker run --gpus all -d --name zac2025 \
  -v $(pwd):/code \
  -v $(pwd)/data:/code/data \
  -v $(pwd)/result:/code/result \
  zac2025:latest

# Enter the running container
docker exec -it zac2025 bash
```

### Option C: Copy code to existing container
```bash
# Start container first
docker run --gpus all -d --name zac2025 \
  -v $(pwd)/data:/code/data \
  -v $(pwd)/result:/code/result \
  zac2025:latest sleep infinity

# Copy code
docker cp . zac2025:/code/

# Enter container
docker exec -it zac2025 bash
```

---

## Step 8: Verify Setup Inside Container

```bash
# Check CUDA
nvcc --version
# Should show: release 12.2

# Check Python and PyTorch (if installed)
python3 --version
python3 -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"

# Check GPU access
nvidia-smi
# Should show your GPU(s)
```

---

## Step 9: Run Your Code

```bash
# Inside container, run prediction
bash predict.sh

# Or run Python directly
python3 infer_and_submit_train_hf.py \
  --test_json data/test.json \
  --frames_root data/frames \
  --api_url http://127.0.0.1:8080 \
  --submission_out result/submission.csv
```

---

## Docker Management Commands

```bash
# View running containers
docker ps

# View all containers
docker ps -a

# Stop container
docker stop zac2025

# Start container
docker start zac2025

# Remove container
docker rm zac2025

# View container logs
docker logs -f zac2025

# Delete image
docker rmi zac2025:latest

# Check image size
docker images | grep zac2025

# Copy files from container
docker cp zac2025:/code/result/submission.csv ./result/

# Copy files to container
docker cp ./data/test.json zac2025:/code/data/
```

---

## Troubleshooting

### Issue 1: GPU not detected in Docker
```bash
# Verify nvidia-docker installation
docker run --rm --gpus all nvidia/cuda:12.2.0-devel-ubuntu22.04 nvidia-smi

# If failed, reinstall nvidia-container-toolkit
sudo apt-get install --reinstall -y nvidia-container-toolkit
sudo systemctl restart docker
```

### Issue 2: Permission denied errors
```bash
# Add user to docker group
sudo usermod -aG docker $USER
newgrp docker

# Or use sudo for all docker commands
sudo docker ...
```

### Issue 3: Out of memory (OOM)
```bash
# Monitor GPU memory in real-time
docker exec zac2025 nvidia-smi -l 1

# Increase Docker memory limit (if needed)
# Edit /etc/docker/daemon.json and restart Docker
```

### Issue 4: Port already in use
```bash
# If using llama-server on port 8080
docker run --gpus all -it -p 8080:8080 zac2025:latest
```

### Issue 5: Slow build due to dependencies
```bash
# Use BuildKit for faster builds
DOCKER_BUILDKIT=1 docker build -t zac2025:latest -f Dockerfile .
```

---

## Complete Quick Start Script

Save this as `setup_docker.sh`:

```bash
#!/bin/bash

set -e  # Exit on error

echo "======================================"
echo "Docker Setup for Ubuntu with CUDA 12.2"
echo "======================================"

# Step 1: Update system
echo "Step 1: Updating system..."
sudo apt-get update && sudo apt-get upgrade -y

# Step 2: Install Docker
echo "Step 2: Installing Docker..."
sudo apt-get install -y docker.io docker-compose

# Step 3: Setup Docker without sudo
echo "Step 3: Setting up Docker without sudo..."
sudo groupadd docker 2>/dev/null || true
sudo usermod -aG docker $USER
newgrp docker

# Step 4: Install NVIDIA driver (if not installed)
if ! command -v nvidia-smi &> /dev/null; then
    echo "Step 4: Installing NVIDIA driver 535.86.10..."
    # Add NVIDIA repository and install
    sudo apt-get install -y nvidia-driver-535
else
    echo "Step 4: NVIDIA driver already installed"
    nvidia-smi
fi

# Step 5: Install NVIDIA Container Toolkit
echo "Step 5: Installing NVIDIA Container Toolkit..."
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
  sudo tee /etc/apt/sources.list.d/nvidia-docker.list > /dev/null
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo systemctl restart docker

# Step 6: Build Docker image
echo "Step 6: Building Docker image..."
if [ -f "Dockerfile" ]; then
    docker build -t zac2025:latest -f Dockerfile .
    echo "✓ Docker image built successfully!"
else
    echo "✗ Dockerfile not found!"
    exit 1
fi

echo ""
echo "======================================"
echo "Setup Complete!"
echo "======================================"
echo ""
echo "Next steps:"
echo "1. Verify GPU access:"
echo "   docker run --rm --gpus all nvidia/cuda:12.2.0-devel-ubuntu22.04 nvidia-smi"
echo ""
echo "2. Run your container:"
echo "   docker-compose up -d"
echo "   docker-compose exec zac2025 bash"
echo ""
echo "3. Or use docker command:"
echo "   docker run --gpus all -it zac2025:latest bash"
echo ""
```

Run it:
```bash
chmod +x setup_docker.sh
bash setup_docker.sh
```

---

## Summary

| Step | Command | Purpose |
|------|---------|---------|
| 1 | `sudo apt-get install docker.io` | Install Docker |
| 2 | `sudo apt-get install cuda-drivers-535` | Install NVIDIA Driver |
| 3 | `sudo apt-get install nvidia-container-toolkit` | Enable GPU in Docker |
| 4 | `docker build -t zac2025:latest .` | Build your image |
| 5 | `docker run --gpus all -it zac2025:latest` | Run container with GPU |

---

## Notes

- **CUDA Version**: 12.2 (from Dockerfile)
- **Driver Version**: 535.86.10 (must match BTC requirements)
- **Base OS**: Ubuntu 22.04
- **GPU Support**: Yes (nvidia-docker enabled)
- **Data Mounting**: Local `/data` → Container `/code/data`
- **Results**: Local `/result` → Container `/code/result`
