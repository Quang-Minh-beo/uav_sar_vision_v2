# Autonomous Mobile Robot Simulation (MVP 1 + MVP 2 + MVP 3)

Complete Python simulation system inherited from the professor's `BTH1`–`BTH5` and `Code_Mapping_GridMap V4` coursework, integrating Differential Drive kinematics, 2D LiDAR simulation, Point Cloud & Occupancy Grid mapping, A* global planning, DWA local obstacle avoidance, and Odometry + ICP + EKF SLAM.

## 1. Installation
```powershell
cd "D:\học trên lớp robot tự hành\autonomous_mobile_robot"
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Running the Unified GUI
```powershell
.\.venv\Scripts\python.exe main.py --scenario teacher_default --mode slam --planner hybrid
```
Available scenarios: `empty`, `teacher_default`, `single_static`, `multi_obstacles`, `narrow_passage`, `dynamic_obstacle`, `no_path`.  
Available modes: `slam`, `mapping_gt`, `localization`, `odom_only`.  
Available local planners: `dwa`, `ann`, `hybrid` (ANN + DWA Safety Shield).

## 2b. Training the Hybrid ANN + DWA Model
```powershell
# Launch Tkinter TrainerGUI (Pure PPO / Hybrid PPO + DWA Shield / DWA Warm-Start + Hybrid PPO)
.\.venv\Scripts\python.exe train_hybrid.py --gui

# Or train headless from CLI
.\.venv\Scripts\python.exe train_hybrid.py --mode warmstart_hybrid --reward fast --warmstart-samples 2500 --updates 60 --lr 0.00005 --save models/hybrid_ann_dwa_weights.npz
```

### Headless Simulation Smoke Run
```powershell
.\.venv\Scripts\python.exe main.py --headless --scenario teacher_default --mode slam --goal 8 4 --steps 300
```

## 3. Using the GUI
- **Manual Control**: Use `W`/`A`/`S`/`D`, `Space` (brake), `R` (reset), or the on-screen Manual Drive buttons.
- **LiDAR & Mapping**: LiDAR scans update in real time in Panel 2 (Ego Frame), Panel 3 (Point Cloud Map), and Panel 4 (Occupancy Grid Map).
- **Set Destination & Autonomous Mode**: Click anywhere on Panel 1 (World View) or Panel 4 (Occupancy Grid Map), or press **Set Goal (Click)**, to trigger A* global planning + DWA LiDAR navigation.
- **SLAM vs Mapping Mode**: Switch between **SLAM Mode (EKF+ICP)** and **Mapping Mode (GT)** using the mode buttons.
- **Save / Load / Reset Map**: Use **Save Map** / **Load Map** (`.npz` format compatible with teacher's `grid_map_1.npz`), **Reset Map**, and **Wall Soft/Lock**.

## 4. Running Tests & Benchmarks
```powershell
# Run all 19 unit & integration tests
.\.venv\Scripts\python.exe -m pytest -v

# Run 10-scenario benchmark suite
$env:PYTHONPATH='.'; .\.venv\Scripts\python.exe tests\run_benchmarks.py

# Compare DWA vs ANN vs Hybrid (ANN + DWA)
$env:PYTHONPATH='.'; .\.venv\Scripts\python.exe tests\benchmark_dwa_vs_ann_hybrid.py
```
