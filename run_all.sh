#!/bin/bash
# Master runner: clear stale caches and rerun all 15 methods
set -e

BASE="/home/stalin/Desktop/PDFL-RNA/RNA_comparison"
FEAT="$BASE/features"
LOG="$BASE/logs"
mkdir -p "$LOG"

echo "========================================"
echo " RNA-Ligand Benchmark — Full Rerun"
echo " $(date)"
echo "========================================"

# Step 1: Clear ALL stale feature caches
echo ""
echo "[1/2] Clearing stale feature caches..."
rm -f "$FEAT"/*.npy
echo "      Done — features/ is clean."

# Step 2: Run all 15 methods
echo ""
echo "[2/2] Running all 15 methods..."
echo ""

run_method() {
    local num=$1
    local name=$2
    local script=$3
    echo "-------- Method $num: $name --------"
    python "$BASE/$script" 2>&1 | tee "$LOG/method${num}_$(date +%Y%m%d_%H%M%S).log"
    echo "      Method $num done: $(date)"
    echo ""
}

run_method "01" "ESPH"           "method01_esph.py"
run_method "02" "IMCP-SF"        "method02_imcp.py"
run_method "03" "OnionNet"       "method03_onionnet.py"
run_method "04" "ET-Score"       "method04_etscore.py"
run_method "05" "EISA-Score"     "method05_eisa.py"
run_method "06" "PerSpect-ML"    "method06_perspect.py"
run_method "07" "PPS-ML"         "method07_pps.py"
run_method "08" "Pafnucy"        "method08_pafnucy.py"
run_method "09" "PointCloud"     "method09_pointcloud.py"
run_method "10" "OPRC-GBT"       "method10_oprc.py"
run_method "11" "DeepDTAF"       "method11_deepdtaf.py"
run_method "12" "CAPLA"          "method12_capla.py"
run_method "13" "GraphscoreDTA"  "method13_graphscore.py"
run_method "14" "CL-GNN"         "method14_clgnn.py"
run_method "15" "PredBinding"    "method15_predbinding.py"

echo "========================================"
echo " ALL DONE: $(date)"
echo " Results saved in: $BASE/results/"
echo "========================================"
