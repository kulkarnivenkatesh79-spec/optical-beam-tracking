"""
final_run.py  (v7 - connection fix + correct red line)
====================================
WHAT YOU SEE IN AIRSIM:
  GREEN line + sphere  = ray from drone to TRUE target position
  RED   line + sphere  = ray from drone to KALMAN predicted target position
  WHITE dot            = drone body (base of both rays)
  When Kalman is accurate, red overlaps green exactly.

JOYSTICK WINDOW (mouse drag the circles):
  Left  circle  = Forward(up) / Back(down) / Left / Right strafe
  Right circle  = Yaw left/right  +  Up/Down altitude
  Keyboard: WASD = move, Q/E = up/down, J/L = yaw, SPACE = hover, ESC = quit

FIXES vs v6:
  1. pygame.event.clear() before main loop — prevents stale QUIT event from
     immediately shutting down on re-run after Ctrl+C crash.
  2. Red line now shows drone→Kalman-predicted-target (not a meaningless
     rotation of the drone's own XY).  Both lines originate at the drone,
     so the angular gap between green and red is the true gimbal pointing error.
  3. Removed artificial DISPLAY_SCALE amplification — errors are now true-scale.
"""

import sys, math, time, json, socket, threading
import numpy as np
import airsim
import pygame

sys.path.append(r"C:\Users\kulka\OneDrive\Desktop\Gimbal_Final_Results")
from Brain.kalman_filter import KalmanGimbalTracker

# ─── TUNING ───────────────────────────────────────────────────────────────────
SPEED      = 5.0   # m/s horizontal
SPEED_Z    = 3.0   # m/s vertical
YAW_RATE   = 45.0  # deg/s
DT         = 0.1   # loop period seconds

# ─── SHARED BETWEEN THREADS ───────────────────────────────────────────────────
_stop = threading.Event()
_lock = threading.Lock()

# Commands: pygame writes, AirSim reads
_vx = _vy = _vz = _yr = 0.0
_hover = False

# Telemetry: AirSim writes, pygame reads
_telem = dict(step=0, pan_err=0.0, tilt_err=0.0, lock_pct=100.0,
              gated=False, vx=0.0, vy=0.0, vz=0.0)

# ─────────────────────────────────────────────────────────────────────────────
# AIRSIM THREAD
# ─────────────────────────────────────────────────────────────────────────────
def airsim_worker():
    global _vx, _vy, _vz, _yr, _hover

    # ── connect ──────────────────────────────────────────────────────────────
    client = airsim.MultirotorClient()
    print("Connecting...")
    for i in range(15):
        if _stop.is_set(): return
        try:
            client.ping()
            print("Connected!")
            break
        except Exception:
            print("  retry %d/15" % (i+1))
            time.sleep(1)
    else:
        print("Cannot connect to AirSim.")
        _stop.set()
        return

    # ── takeoff ──────────────────────────────────────────────────────────────
    try:
        client.enableApiControl(True)
        client.armDisarm(True)
        print("Taking off...")
        client.takeoffAsync().join()
        client.moveToZAsync(-20, 3).join()
        print("Airborne at Z=-20")
    except Exception as e:
        print("Takeoff error: %s" % e)
        _stop.set()
        return

    # ── read ground Z AFTER takeoff ──────────────────────────────────────────
    # In AirSim NED: drone at -20 means 20 m above ground.
    # Ground is at Z ≈ 0 in NED world frame.
    GROUND_Z = 1.0   # slightly below world origin = visible ground level NED

    # ── Kalman tracker ───────────────────────────────────────────────────────
    tracker = KalmanGimbalTracker(
        dt=DT, jerk_std=2.5, measure_std=0.6,
        prediction_horizon=0.15, alpha=0.10, gate_threshold=16.266
    )
    tracker.reset(np.array([10.0, 0.0, -3.0]))

    # ── telemetry socket ─────────────────────────────────────────────────────
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def safe(fn, *a, **k):
        try:
            return fn(*a, **k)
        except Exception as e:
            s = str(e).lower()
            if any(x in s for x in ("connect", "remote", "rpc", "eof", "refused")):
                print("AirSim disconnected: %s" % e)
                _stop.set()
            return None

    def adiff(a, b):
        return abs((a - b + math.pi) % (2 * math.pi) - math.pi)

    step       = 0
    avoiding   = False
    avoid_end  = 0.0
    LINE_DUR   = DT * 2.5   # lines stay visible for 2.5 loop cycles

    print("AirSim loop started.")

    while not _stop.is_set():
        t0 = time.time()

        # ── flush old debug lines ─────────────────────────────────────────
        safe(client.simFlushPersistentMarkers)

        t = time.time()

        # ── simulated circular target (what the gimbal tracks) ────────────
        tgt = np.array([10 + 5*math.cos(t),
                        5  * math.sin(t),
                        -3.0])
        meas = tgt + np.random.normal(0, 0.5, 3)

        # ── EKF update ────────────────────────────────────────────────────
        result = tracker.update(meas)
        if result is None:
            time.sleep(DT); continue
        pan, tilt = result
        step += 1

        # ── real drone position ───────────────────────────────────────────
        sr = safe(client.getMultirotorState)
        if sr is None:
            time.sleep(DT); continue
        dp = sr.kinematics_estimated.position
        dx, dy, dz = dp.x_val, dp.y_val, dp.z_val

        # ── error metrics ─────────────────────────────────────────────────
        true_pan  = math.atan2(tgt[1], tgt[0])
        true_tilt = math.atan2(tgt[2], math.sqrt(tgt[0]**2 + tgt[1]**2) + 1e-8)
        pan_err   = adiff(true_pan,  pan)
        tilt_err  = adiff(true_tilt, tilt)
        lock_pct  = tracker.lock_pct

        # ══════════════════════════════════════════════════════════════════
        #  VISUALIZATION:
        #
        #  Both rays originate at the DRONE position.
        #
        #  GREEN ray = drone → TRUE target
        #              Shows where the target actually is.
        #
        #  RED ray   = drone → KALMAN predicted target
        #              Reconstructed from EKF pan/tilt using the true
        #              slant-range (range is unobservable from angles alone,
        #              so fixing it isolates the pure angular error).
        #
        #  WHITE dot  = drone body (base of both rays)
        #
        #  When the filter is perfect: red overlaps green exactly.
        #  The angular gap between them IS the real gimbal pointing error.
        # ══════════════════════════════════════════════════════════════════

        # ── drone position (base of both rays) ───────────────────────────
        drone_pt = airsim.Vector3r(dx, dy, dz)

        # ── GREEN endpoint = TRUE target ──────────────────────────────────
        green_pt = airsim.Vector3r(tgt[0], tgt[1], tgt[2])

        # ── RED endpoint = KALMAN predicted target ────────────────────────
        # Reconstruct 3D position from EKF pan/tilt angles.
        # We use the TRUE slant-range so the ray length is the same as green,
        # making the angular error visually clear without any artificial scaling.
        #
        # Convention (matches how true_tilt is computed above):
        #   pan  = atan2(y, x)
        #   tilt = atan2(z, horiz)   → z negative in NED = upward = negative tilt
        #
        tgt_slant  = math.sqrt(tgt[0]**2 + tgt[1]**2 + tgt[2]**2) + 1e-8
        pred_horiz = tgt_slant * math.cos(tilt)   # horizontal reach
        pred_x     = pred_horiz * math.cos(pan)
        pred_y     = pred_horiz * math.sin(pan)
        pred_z     = tgt_slant  * math.sin(tilt)  # tilt negative → pred_z negative (upward in NED)
        red_pt     = airsim.Vector3r(pred_x, pred_y, pred_z)

        # ── draw GREEN ray: drone → true target ───────────────────────────
        safe(client.simPlotLineStrip,
             [drone_pt, green_pt],
             [0.0, 1.0, 0.0, 1.0],
             thickness=16, duration=LINE_DUR, is_persistent=False)
        safe(client.simPlotPoints,
             [green_pt],
             [0.0, 1.0, 0.0, 1.0],
             size=30, duration=LINE_DUR, is_persistent=False)

        # ── draw RED ray: drone → Kalman predicted target ─────────────────
        safe(client.simPlotLineStrip,
             [drone_pt, red_pt],
             [1.0, 0.0, 0.0, 1.0],
             thickness=20, duration=LINE_DUR, is_persistent=False)
        safe(client.simPlotPoints,
             [red_pt],
             [1.0, 0.0, 0.0, 1.0],
             size=30, duration=LINE_DUR, is_persistent=False)

        # ── WHITE dot at drone body so you can see the origin of both rays ─
        safe(client.simPlotPoints,
             [drone_pt],
             [1.0, 1.0, 1.0, 1.0],
             size=25, duration=LINE_DUR, is_persistent=False)

        # ── gimbal camera ─────────────────────────────────────────────────
        if math.isfinite(pan) and math.isfinite(tilt):
            safe(client.simSetCameraPose, "0",
                 airsim.Pose(airsim.Vector3r(0, 0, 0),
                             airsim.to_quaternion(tilt, 0, pan)))

        safe(client.simPrintLogMessage, "KF",
             "pan_err=%.2f tilt_err=%.2f lock=%.0f%%" % (pan_err, tilt_err, lock_pct),
             severity=0)

        # ── obstacle check ────────────────────────────────────────────────
        obs = None
        try:
            d = client.getDistanceSensorData("Distance").distance
            if 0 < d < 4.0:
                obs = d
        except Exception:
            pass

        now = time.time()
        if obs and not avoiding:
            print("OBSTACLE %.1fm!" % obs)
            avoiding  = True
            avoid_end = now + 1.0
            safe(client.moveByVelocityAsync, -2.5, 0, 0, 1.0)
        elif avoiding and now > avoid_end:
            avoiding = False

        # ── movement ──────────────────────────────────────────────────────
        if not avoiding:
            with _lock:
                vx, vy, vz, yr, hov = _vx, _vy, _vz, _yr, _hover

            if hov:
                safe(client.moveByVelocityAsync, 0.0, 0.0, 0.0, DT)
                vx = vy = vz = yr = 0.0
            else:
                safe(client.moveByVelocityAsync,
                     float(vx), float(vy), float(vz), DT,
                     airsim.DrivetrainType.MaxDegreeOfFreedom,
                     airsim.YawMode(is_rate=True, yaw_or_rate=float(yr)))
        else:
            vx = vy = vz = yr = 0.0

        # ── update telemetry ──────────────────────────────────────────────
        with _lock:
            _telem.update(step=step, pan_err=round(pan_err,3),
                          tilt_err=round(tilt_err,3), lock_pct=round(lock_pct,1),
                          gated=tracker.last_gated,
                          vx=round(vx,1), vy=round(vy,1), vz=round(vz,1))

        print("[%4d] err pan=%.3f tilt=%.3f lock=%.1f%% | vx=%.1f vy=%.1f vz=%.1f"
              % (step, pan_err, tilt_err, lock_pct, vx, vy, vz))

        try:
            sock.sendto(json.dumps(_telem).encode(), ("127.0.0.1", 5005))
        except Exception:
            pass

        elapsed = time.time() - t0
        if elapsed < DT:
            time.sleep(DT - elapsed)

    # ── shutdown ──────────────────────────────────────────────────────────────
    print("Landing...")
    try:
        client.landAsync().join()
        client.armDisarm(False)
        client.enableApiControl(False)
    except Exception as e:
        print("Shutdown note: %s" % e)
    sock.close()
    print("AirSim thread done.")


# ─────────────────────────────────────────────────────────────────────────────
# PYGAME JOYSTICK WINDOW  (main thread)
# ─────────────────────────────────────────────────────────────────────────────
pygame.init()
W, H = 500, 600
screen = pygame.display.set_mode((W, H))
pygame.display.set_caption("Drone Joystick  |  ESC = quit")
clk    = pygame.font.SysFont("consolas", 13)
clk2   = pygame.font.SysFont("consolas", 11)
FPS    = pygame.time.Clock()

C_BG     = (12,  14,  22)
C_PANEL  = (25,  29,  44)
C_WHITE  = (215, 222, 235)
C_GREY   = (75,  85, 110)
C_RED    = (220,  60,  60)
C_GREEN  = (40,  185,  90)
C_BLUE   = (55,  135, 215)
C_AMBER  = (235, 165,  35)
C_SBG    = (30,  36,  55)
C_SFILL  = (70,  80, 120)
C_SACT   = (95,  155, 235)

# ── Virtual stick ─────────────────────────────────────────────────────────────
SR   = 85    # stick outer radius
KR   = 24    # knob radius
LCX  = 135   # left  stick centre X
LCY  = 420   # left  stick centre Y
RCX  = 365   # right stick centre X
RCY  = 420   # right stick centre Y

# Stick state
lkx = lky = rkx = rky = 0.0
ldrag = rdrag = False

def stick_down(cx, cy, mx, my):
    return math.hypot(mx - cx, my - cy) < SR

def update_stick(cx, cy, mx, my):
    dx, dy = mx - cx, my - cy
    d = math.hypot(dx, dy)
    if d > SR:
        dx, dy = dx / d * SR, dy / d * SR
    return dx / SR, dy / SR

def draw_stick(cx, cy, kx, ky, drag, label):
    pygame.draw.circle(screen, C_SBG,   (cx, cy), SR)
    pygame.draw.circle(screen, C_GREY,  (cx, cy), SR, 1)
    pygame.draw.line(screen, C_GREY, (cx-SR, cy), (cx+SR, cy), 1)
    pygame.draw.line(screen, C_GREY, (cx, cy-SR), (cx, cy+SR), 1)
    kpx = int(cx + kx * SR)
    kpy = int(cy + ky * SR)
    col = C_SACT if drag else C_SFILL
    pygame.draw.circle(screen, col, (kpx, kpy), KR)
    pygame.draw.circle(screen, C_GREY, (kpx, kpy), KR, 1)
    t = clk2.render(label, True, C_GREY)
    screen.blit(t, (cx - t.get_width()//2, cy + SR + 6))

# Button rects
R_HOVER = pygame.Rect(W//2 - 60, 525, 120, 34)
R_UP    = pygame.Rect(LCX - 36, 310, 72, 28)
R_DOWN  = pygame.Rect(LCX - 36, 342, 72, 28)

btn_hover = False
btn_up    = False
btn_down  = False

def draw_btn(r, label, col, pressed):
    c = tuple(min(255, x+50) for x in col) if pressed else col
    pygame.draw.rect(screen, c, r, border_radius=6)
    t = clk2.render(label, True, C_WHITE)
    screen.blit(t, (r.centerx - t.get_width()//2, r.centery - t.get_height()//2))

def draw():
    screen.fill(C_BG)

    # Title
    title = clk.render("DRONE JOYSTICK CONTROL", True, C_WHITE)
    screen.blit(title, (W//2 - title.get_width()//2, 10))

    # Metrics
    with _lock:
        s = dict(_telem)

    def mc(v, lo, hi):
        return C_GREEN if v < lo else C_AMBER if v < hi else C_RED

    cards = [
        ("Step",     "%d"     % s["step"],      C_WHITE),
        ("Pan err",  "%.3f"   % s["pan_err"],   mc(s["pan_err"],  0.05, 0.15)),
        ("Tilt err", "%.3f"   % s["tilt_err"],  mc(s["tilt_err"], 0.05, 0.15)),
        ("Lock",     "%.0f%%" % s["lock_pct"],  mc(100-s["lock_pct"], 10, 25)),
        ("Gated",    "YES" if s["gated"] else "NO",
                     C_RED if s["gated"] else C_GREEN),
        ("Vx", "%.1f"%s["vx"], C_BLUE),
        ("Vy", "%.1f"%s["vy"], C_BLUE),
        ("Vz", "%.1f"%s["vz"], C_BLUE),
    ]
    cw = W // 4
    for i, (lbl, val, col) in enumerate(cards):
        bx = (i % 4) * cw + 5
        by = 30 + (i // 4) * 42
        pygame.draw.rect(screen, C_PANEL, (bx, by, cw-4, 38), border_radius=5)
        screen.blit(clk2.render(lbl, True, C_GREY),  (bx+5, by+3))
        screen.blit(clk.render( val, True, col),      (bx+5, by+17))

    # Guide
    guide = [
        "LEFT  stick / WASD  — forward/back/strafe",
        "RIGHT stick X / J,L — yaw left / right",
        "RIGHT stick Y / Q,E — ascend / descend",
        "SPACE or HOVER btn  — stop all motion",
        "ESC or close window — land and exit",
    ]
    gy = 122
    for g in guide:
        screen.blit(clk2.render(g, True, C_GREY), (12, gy))
        gy += 14

    # Line legend
    pygame.draw.rect(screen, C_PANEL, (8, 196, W-16, 36), border_radius=4)
    pygame.draw.line(screen, C_RED,   (18, 207), (75, 207), 4)
    screen.blit(clk2.render("RED  = Kalman predicted target (from drone)", True, C_RED),   (82, 201))
    pygame.draw.line(screen, C_GREEN, (18, 223), (75, 223), 3)
    screen.blit(clk2.render("GRN  = True target position (from drone)",    True, C_GREEN), (82, 217))

    # Stick panel background
    pygame.draw.rect(screen, C_PANEL, (8, 290, W-16, 230), border_radius=8)

    # Buttons inside stick panel
    draw_btn(R_UP,   "ASCEND",    (35, 75, 150), btn_up)
    draw_btn(R_DOWN, "DESCEND",   (35, 75, 150), btn_down)

    # Sticks
    draw_stick(LCX, LCY, lkx, lky, ldrag, "FWD / STRAFE")
    draw_stick(RCX, RCY, rkx, rky, rdrag, "YAW / ALT")

    # Hover button
    draw_btn(R_HOVER, "[ HOVER / STOP ]", (50, 50, 70), btn_hover)

    pygame.display.flip()


# ── Start AirSim background thread ───────────────────────────────────────────
bg = threading.Thread(target=airsim_worker, daemon=True)
bg.start()
print("Joystick window ready. Click sticks to move drone. ESC to quit.")

# ── FIX 1: Flush stale events (QUIT/ESC) left over from a previous Ctrl+C crash
pygame.event.clear()
time.sleep(0.1)   # tiny grace period so the window is fully rendered before we poll

# ── Main loop ─────────────────────────────────────────────────────────────────
try:
    while not _stop.is_set():
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                _stop.set()
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
                _stop.set()

            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                mx, my = ev.pos
                if stick_down(LCX, LCY, mx, my):
                    ldrag = True
                    lkx, lky = update_stick(LCX, LCY, mx, my)
                elif stick_down(RCX, RCY, mx, my):
                    rdrag = True
                    rkx, rky = update_stick(RCX, RCY, mx, my)
                elif R_HOVER.collidepoint(mx, my):
                    btn_hover = not btn_hover
                elif R_UP.collidepoint(mx, my):
                    btn_up = True
                elif R_DOWN.collidepoint(mx, my):
                    btn_down = True

            elif ev.type == pygame.MOUSEMOTION:
                mx, my = ev.pos
                if ldrag:
                    lkx, lky = update_stick(LCX, LCY, mx, my)
                if rdrag:
                    rkx, rky = update_stick(RCX, RCY, mx, my)

            elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
                if ldrag:
                    ldrag = False; lkx = lky = 0.0
                if rdrag:
                    rdrag = False; rkx = rky = 0.0
                btn_up   = False
                btn_down = False

        if _stop.is_set():
            break

        # Any stick movement cancels hover
        if abs(lkx) > 0.05 or abs(lky) > 0.05 or abs(rkx) > 0.05 or abs(rky) > 0.05:
            btn_hover = False

        # ── keyboard input ────────────────────────────────────────────────
        keys = pygame.key.get_pressed()
        vx = vy = vz = yr = 0.0

        if keys[pygame.K_w]:     vx =  SPEED
        elif keys[pygame.K_s]:   vx = -SPEED
        if keys[pygame.K_d]:     vy =  SPEED
        elif keys[pygame.K_a]:   vy = -SPEED
        if keys[pygame.K_q]:     vz = -SPEED_Z
        elif keys[pygame.K_e]:   vz =  SPEED_Z
        if keys[pygame.K_l]:     yr =  YAW_RATE
        elif keys[pygame.K_j]:   yr = -YAW_RATE
        if keys[pygame.K_SPACE]: btn_hover = True

        # ── add stick contribution ────────────────────────────────────────
        vx += -lky * SPEED        # left stick up   = forward
        vy +=  lkx * SPEED        # left stick right = strafe right
        yr +=  rkx * YAW_RATE     # right stick X   = yaw
        vz += -rky * SPEED_Z      # right stick up  = ascend (NED neg)

        # ── altitude buttons ──────────────────────────────────────────────
        if btn_up:   vz -= SPEED_Z
        if btn_down: vz += SPEED_Z

        # ── clamp ─────────────────────────────────────────────────────────
        vx = max(-SPEED,    min(SPEED,    vx))
        vy = max(-SPEED,    min(SPEED,    vy))
        vz = max(-SPEED_Z,  min(SPEED_Z,  vz))
        yr = max(-YAW_RATE, min(YAW_RATE, yr))

        # ── push to AirSim thread ─────────────────────────────────────────
        with _lock:
            _vx    = vx
            _vy    = vy
            _vz    = vz
            _yr    = yr
            _hover = btn_hover

        draw()
        FPS.tick(30)

except Exception as e:
    print("Pygame error: %s" % e)

finally:
    _stop.set()
    print("Shutting down, waiting up to 10s for AirSim to land...")
    bg.join(timeout=10)
    pygame.quit()
    print("Done.")