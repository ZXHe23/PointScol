#!/bin/bash

# ================= Configuration Area =================
GPU_ID=0
CLS_NAME="5class10fold"
TOTAL_MODELS=7
LOG_DIR="logs"

# ================= Helper Functions: Colors & Logging =================
# Define color codes
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# Create log directory
mkdir -p $LOG_DIR

# Get current time
get_time() {
    date "+%Y-%m-%d %H:%M:%S"
}

# Log printing functions
log_info() {
    echo -e "${BLUE}[INFO  $(get_time)]${NC} $1"
}

log_step() {
    echo -e "\n${CYAN}============================================================${NC}"
    echo -e "${CYAN}>> Stage $1: $2${NC}"
    echo -e "${CYAN}============================================================${NC}"
}

log_success() {
    echo -e "${GREEN}[SUCCESS $(get_time)]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR   $(get_time)]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN    $(get_time)]${NC} $1"
}

# Script timing start
START_TIME=$(date +%s)

# ================= Stage 1: Generate Data =================
log_step "1/3" "Generating test datasets"

log_info "Executing: python ./tools/generate_datasets.py"
python ./tools/generate_datasets.py

# Check if the previous command was successful ($? being 0 means success)
if [ $? -ne 0 ]; then
    log_error "Data generation failed, script terminated!"
    exit 1
else
    log_success "Test datasets generation completed."
fi

# ================= Stage 2: Model Testing =================
log_step "2/3" "Testing with models (Total ${TOTAL_MODELS} models)"
log_info "Config info: GPU_ID=${GPU_ID} | CLS_NAME=${CLS_NAME}"

FAILED_MODELS=()

for ((MODEL_INDEX=1; MODEL_INDEX<=TOTAL_MODELS; MODEL_INDEX++)); do
    echo "------------------------------------------------------------"
    log_info "Testing model progress: [${MODEL_INDEX}/${TOTAL_MODELS}]"
    log_info "Experiment Name: ${CLS_NAME}_${MODEL_INDEX}"
    
    # Record start time for single model
    MODEL_START=$(date +%s)
    
    CUDA_VISIBLE_DEVICES=$GPU_ID python main.py \
        --test \
        --config cfgs/recon/finetune_modelnet_pgst.yaml \
        --exp_name ${CLS_NAME}_${MODEL_INDEX} \
        --model_index $MODEL_INDEX \
        --save_path result/ \
        --ckpts experiments/${CLS_NAME}_${MODEL_INDEX}/ckpt-best.pth
        
    RET_CODE=$?
    MODEL_END=$(date +%s)
    DURATION=$((MODEL_END - MODEL_START))
    
    if [ $RET_CODE -eq 0 ]; then
        log_success "Model ${MODEL_INDEX} testing completed (Duration: ${DURATION}s)"
    else
        log_error "Error occurred during testing of model ${MODEL_INDEX}!"
        FAILED_MODELS+=($MODEL_INDEX)
        # Here we choose to continue testing the next model. If you want to stop on error, uncomment the line below
        # exit 1 
    fi
done

# ================= Stage 3: Result Analysis =================
log_step "3/3" "Analyzing final results"

if [ ${#FAILED_MODELS[@]} -ne 0 ]; then
    log_warn "Warning: The following models failed testing, which may affect final analysis results: ${FAILED_MODELS[*]}"
fi

log_info "Executing: python ./tools/5class_code.py"
python ./tools/5class_code.py

if [ $? -eq 0 ]; then
    log_success "Result analysis completed."
else
    log_error "Result analysis script execution failed."
    exit 1
fi

# ================= Summary =================
END_TIME=$(date +%s)
TOTAL_DURATION=$((END_TIME - START_TIME))

echo -e "\n${GREEN}============================================================${NC}"
echo -e "${GREEN}All tasks execution finished${NC}"
echo -e "Total duration: $(($TOTAL_DURATION / 60)) min $(($TOTAL_DURATION % 60)) sec"
if [ ${#FAILED_MODELS[@]} -ne 0 ]; then
    echo -e "${RED}Failed model indices: ${FAILED_MODELS[*]}${NC}"
else
    echo -e "${GREEN}All steps completed successfully!${NC}"
fi
echo -e "${GREEN}============================================================${NC}"