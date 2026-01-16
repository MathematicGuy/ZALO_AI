# Quick Docker Build & Run
# Build the image
docker build -t zac2025:latest -f Dockerfile .

# Run the container
docker run --gpus all -it --rm -v $(pwd):/code zac2025:latest

# Or copy to existing container
sudo docker cp d:\ZALO_AI\final_code zac2025:/code/
