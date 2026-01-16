#!/bin/bash

# Define paths based on Zalo AI Challenge Docker structure
# Input: /data
# Output: /result
INPUT_JSON="/data/public_test/public_test.json"
VIDEO_ROOT="/data/public_test/videos"
FRAMES_ROOT="/tmp/frames"  # Use temporary directory for extracted frames
OUTPUT_CSV="/result/submission.csv"
MODEL_PATH="Qwen3-4B-SFT.gguf"
SERVER_PORT=8080
API_URL="http://127.0.0.1:${SERVER_PORT}"

# Ensure output directory exists
mkdir -p /result
mkdir -p "$FRAMES_ROOT"

# Function to get current time in seconds
get_time() {
    python -c 'import time; print(time.time())'
}

echo "========================================"
echo "Starting RoadBuddy Prediction Pipeline"
echo "========================================"

# 1. Start llama-server
echo "[1/3] Starting llama-server..."
start_load=$(get_time)

# Adjust --n-gpu-layers based on available hardware in the container
# Assuming GPU is available. If CPU only, remove --n-gpu-layers or set to 0.
./llama-server -m "$MODEL_PATH" --port "$SERVER_PORT" --ctx-size 4096 --n-gpu-layers 99 > llama_server.log 2>&1 &
SERVER_PID=$!

# Wait for server to be ready
echo "Waiting for server at $API_URL..."
MAX_RETRIES=60
count=0
while ! curl -s "$API_URL/health" > /dev/null; do
    sleep 1
    count=$((count+1))
    if [ $count -ge $MAX_RETRIES ]; then
        echo "Error: Server failed to start within $MAX_RETRIES seconds."
        cat llama_server.log
        kill $SERVER_PID
        exit 1
    fi
done

end_load=$(get_time)
load_time=$(python -c "print($end_load - $start_load)")
echo "✓ Server is ready."
echo "Time load model: ${load_time} s"

# 2. Run Inference Script
echo "[2/3] Running inference script..."
# Note: We do NOT use --skip_extract because we are in a fresh container
# and need to extract frames from /data/public_test/videos to /tmp/frames
python infer_and_submit_train_hf.py \
    --test_json "$INPUT_JSON" \
    --video_root "$VIDEO_ROOT" \
    --frames_root "$FRAMES_ROOT" \
    --api_url "$API_URL" \
    --num_extract_frames 4 \
    --short_side 336 \
    --max_images 3 \
    --submission_out "$OUTPUT_CSV"

# 3. Cleanup
echo "[3/3] Stopping server..."
kill $SERVER_PID

echo "========================================"
echo "Prediction Complete."
echo "Submission saved to: $OUTPUT_CSV"
