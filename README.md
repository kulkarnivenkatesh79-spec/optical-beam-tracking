# 🎯 Real-Time Optical Beam Tracking — EKF + UE5 Simulation

A full-stack software system for locking a narrow optical beam onto a moving drone across 50–500 m, using an Extended Kalman Filter (EKF) and a complete simulation environment built in Unreal Engine 5 + Microsoft AirSim.

> **Status:** Simulation validated. Hardware abstraction layer ready for Pixhawk/MAVLink integration.

---

## 📽️ Demo

### Unreal Engine 5 — Live Tracking Simulation
https://github.com/user-attachments/assets/unreal_engine_simulation.mp4

### Tracking Animation — EKF Beam Lock
![Tracking Animation](tracking_animation.gif)

### Analytics — Lag Compensation vs Raw GPS
![Lag Compensation Analytics](lag_compensation_analytics.png)

> **Left plot:** Arc-turn prediction (green dashed) matches true drone path (cyan) at 97% lock vs 6% for raw GPS (red dots).  
> **Right plot:** Position error stays below 0.5 m lock zone consistently with EKF prediction; raw GPS spikes to 1.75 m.

---

## 📌 What This Does

A ground-based gimbal must continuously point a narrow optical beam at a drone flying a circular path. The core challenge: **GPS telemetry arrives 100–200 ms late**, and raw GPS has σ = 0.5 m Gaussian noise. This system solves both problems.

| Problem | Solution |
|---------|----------|
| GPS latency (100–200 ms) | Coordinated-turn arc forward prediction |
| GPS noise (σ = 0.5 m) | Kalman filter smoothing + Mahalanobis gating |
| Sudden manoeuvres | Adaptive process noise scaling |
| Outlier GPS fixes | Innovation gating (χ² 99th percentile, 3-DOF) |

---

## 📊 Performance Results

| Metric | Result |
|--------|--------|
| Pan / Tilt tracking error | < 0.05 rad consistently |
| Beam lock percentage (EKF) | **97%** during dynamic circular flight |
| Beam lock percentage (Raw GPS) | 6% |
| Mean position error (EKF) | 0.22 m |
| Mean position error (Raw GPS) | 0.96 m |
| GPS noise handled | σ = 0.5 m Gaussian, real-time |
| Loop rate | 10 Hz, < 10 ms processing overhead |

---

## 🗂️ Project Structure

```
optical-beam-tracking/
│
├── kalman_filter.py               # Core EKF implementation
├── final_run.py                   # Full simulation runner (AirSim + Pygame)
├── tracking_animation.gif         # Animated gimbal tracking result
├── lag_compensation_analytics.png # Analytics: prediction vs raw GPS
├── unreal_engine_simulation.mp4   # Screen recording of live UE5 simulation
└── README.md
```

---

## 🧠 Kalman Filter — `kalman_filter.py`

A 9-state Extended Kalman Filter tracking **position + velocity + acceleration** in 3D.

### State Vector
```
x = [px, py, pz,  vx, vy, vz,  ax, ay, az]
         position    velocity    acceleration
```

### Key Features

**Mahalanobis Innovation Gating**
Rejects GPS outliers using the χ² 99th-percentile threshold (11.345 for 3-DOF). Bad measurements are dropped without corrupting the filter state.

**Joseph-Form Covariance Update**
Uses the numerically stable Joseph form `P = (I−KH)P(I−KH)ᵀ + KRKᵀ` to prevent covariance matrix from going non-positive-definite.

**Adaptive Process Noise Scaling**
Monitors the ratio of actual vs expected innovation covariance. Scales `Q` between 0.5×–4× to tighten during calm flight and loosen during manoeuvres.

**Coordinated-Turn Arc Prediction**
Forward-predicts drone position by `τ` seconds using arc geometry instead of a linear extrapolation. Computes turn rate `ω` from `v × a`, smooths it via EMA, then applies:
```
Δx = (sin(ωτ)/ω)·vx − ((1−cos(ωτ))/ω)·vy
Δy = ((1−cos(ωτ))/ω)·vx + (sin(ωτ)/ω)·vy
```
Falls back to quadratic for near-straight flight (`|ω| < 5×10⁻³`).

**WGS84 → ENU → Gimbal Frame Pipeline**
Full coordinate transform from GPS lat/lon/alt to local East-North-Up to gimbal pan/tilt commands.

---

## 🖥️ Simulation Runner — `final_run.py`

Connects the Kalman filter to Microsoft AirSim over TCP/RPC inside Unreal Engine 5.

### Architecture
```
┌─────────────────────────────────┐
│         Unreal Engine 5         │
│   ┌───────────┐  ┌───────────┐  │
│   │   Drone   │  │  Gimbal   │  │
│   │  (AirSim) │  │ (virtual) │  │
│   └─────┬─────┘  └─────▲─────┘  │
└─────────┼───────────────┼────────┘
          │ GPS telemetry │ pan/tilt
          ▼               │
   ┌──────────────────────┴───┐
   │    KalmanGimbalTracker   │
   │    (kalman_filter.py)    │
   └──────────────────────────┘
          │
          ▼ UDP stream
   pan_err, tilt_err, lock%
          │
          ▼
   ┌──────────────┐
   │  Pygame UI   │  ← joystick manual control
   └──────────────┘
```

### Threads
- **Thread 1 (10 Hz):** AirSim flight control — reads GPS state, runs EKF, sends gimbal commands, streams telemetry over UDP
- **Main thread:** Pygame joystick UI for manual drone control + live error readout

### Live Visualisation in UE5
- 🟢 **Green ray** — true drone position (ground truth)
- 🔴 **Red ray** — Kalman-predicted gimbal direction
- When locked: rays overlap exactly

---

## 🔌 Hardware Transition (Simulation → Real Drone)

The core algorithm is hardware-agnostic. Only the I/O layer changes:

| In Simulation | On Real Drone | Interface |
|---------------|---------------|-----------|
| AirSim GPS state | Drone GPS telemetry | MAVLink via MAVSDK-Python |
| Simulated gimbal | Physical 2-axis gimbal | Serial/UART or MAVLink `MOUNT_CONTROL` |
| AirSim velocity commands | Pixhawk flight controller | MAVLink `SET_POSITION_TARGET` |
| Same-machine comms | Radio link (ground ↔ drone) | 900 MHz SiK telemetry radio |

A hardware abstraction layer (HAL wrapper class) handles the swap — `kalman_filter.py` stays untouched.

---

## ⚙️ Installation & Usage

### Requirements
```bash
pip install numpy airsim pygame
```

### Run Simulation
```
1. Open the Unreal Engine 5 project with AirSim plugin
2. Press Play in UE5
3. Run: python final_run.py
4. Use joystick or keyboard to fly the drone
5. Watch the green and red rays converge as the filter locks
```

---

## 🛠️ Tech Stack

| Tool | Role |
|------|------|
| Python | Core language |
| NumPy | Matrix algebra for EKF |
| Microsoft AirSim | Drone physics simulation |
| Unreal Engine 5 | 3D simulation environment |
| Pygame | Joystick UI + telemetry display |
| MAVLink / MAVSDK | Hardware integration protocol |
| Pixhawk | Target flight controller (hardware) |

---

## 👤 Author

**Venkatesh Kulkarni**  
B.E. Electronics and Communication Engineering, BMSCE Bengaluru  
[LinkedIn](https://www.linkedin.com/in/venkatesh-kulkarni-8819ab335/) | [GitHub](https://github.com/kulkarnivenkatesh79-spec)

---

## 📄 License

MIT License — open for academic and research use.
