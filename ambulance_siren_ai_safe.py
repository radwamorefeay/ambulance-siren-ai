import serial, time, sys, math, argparse, collections
import numpy as np
# ================== Args ==================
p = argparse.ArgumentParser()
p.add_argument("--port", default="COM7")       
p.add_argument("--baud", type=int, default=115200)
p.add_argument("--win",  type=float, default=1.0, help="window seconds")
p.add_argument("--cal",  type=float, default=10.0, help="quiet calibration seconds")
p.add_argument("--mock", action="store_true", help="run without Arduino; generate synthetic data & run tests")
args = p.parse_args()

PORT, BAUD = args.port, args.baud
WINDOW_SEC  = max(0.5, args.win)
CALIB_SECS  = max(3.0, float(args.cal))
DEBOUNCE_SEC = 1.0

# ================== Signal/AI defaults ==================
RAW_MEAN_ALPHA = 0.005     # running mean of RAW (auto-centering)
EMA_ALPHA      = 0.25      # envelope smoothing (higher = faster)
HP_A           = 0.997     # DC blocker (0.99..0.999)

# Perceptron (conservative)
W1, W2, B   = 1.0, 1.3, -1.0

# Siren band (AM rate)
SIREN_MIN_HZ, SIREN_MAX_HZ   = 0.4, 2.5    # classic band
SIREN2_MIN_HZ, SIREN2_MAX_HZ = 2.5, 4.0    # fast/urban band
PEAK_RATE_EMA_ALPHA          = 0.4         # smooth peak-rate for robust band check

# Peak detection via threshold crossings (+ refractory)
PEAK_FLOOR_BASE   = 0.5     # minimal floor
MIN_PEAK_INTERVAL = 0.20    # allow up to ~5 Hz cycles

# Adaptive amplitude normalization
AMP_AUTO      = True
AMP_NORM_MAX  = 30.0        # will adapt from runtime peaks
DECAY_PEAK    = 0.997

# Anti-false-alarm guards
MIN_X1 = 0.20            # min normalized amplitude
MIN_ENV_ABS = 1.0        # absolute min env_avg after calibration
HITS_TO_TRIGGER = 4      # consecutive positive windows to CLOSE
MISSES_TO_CLEAR = 2      # consecutive negative windows to OPEN

LCD_NORMAL = "Normal Flow"
LCD_AMB    = "Ambulance!!"

# ================== Helpers ==================

def parse_line(line: str):
    try:
        t, v = line.strip().split(",")
        return int(t), int(v)
    except Exception:
        return None


def open_serial():
    ser = serial.Serial(PORT, BAUD, timeout=0.1)
    time.sleep(1.8)       # UNO resets on open
    ser.reset_input_buffer()
    ser.write(b"LCD Start Listening\n")
    return ser


# ================== Detector (stateful) ==================
class SirenDetector:
    def __init__(self):
        # runtime state
        self.envelope = 0.0
        self.raw_mean = 512.0
        self.hp_prev = 0.0
        self.x_prev  = 0.0
        self.env_peak_track = 5.0

        self.env_sum = 0.0
        self.env_cnt = 0

        # crossing-based peak counter
        self.floor_runtime = PEAK_FLOOR_BASE
        self.above_floor = False
        self.last_cross_ts = 0.0
        self.peaks = 0

        # decision & timing
        self.win_t0 = time.time()
        self.last_cmd = None
        self.last_cmd_time = 0.0
        self.consec_hits = 0
        self.consec_misses = 0

        # calibration baseline
        self.BASELINE_ENV = 1.0
        self.AMP_NORM_MAX = AMP_NORM_MAX

        # smoothed peak rate for band check
        self.peak_rate_ema = None

    def calibrate_quiet(self, ser=None, duration_s=CALIB_SECS, mock_reader=None):
        print(f"[CAL] Measuring quiet baseline for {duration_s:.0f}s...")
        t0 = time.time()
        cal_env_vals = []
        cal_env = 0.0
        cal_hp_prev = 0.0
        cal_x_prev = 0.0
        raw_mean = self.raw_mean

        while time.time() - t0 < duration_s:
            if mock_reader is not None:
                line = mock_reader()
            else:
                try:
                    line = ser.readline().decode(errors="ignore")
                except Exception:
                    line = ""
            pz = parse_line(line) if line else None
            if not pz:
                continue
            _, raw = pz
            raw_mean = (1.0 - RAW_MEAN_ALPHA)*raw_mean + RAW_MEAN_ALPHA*raw
            centered = abs(raw - raw_mean)
            hp = HP_A * (cal_hp_prev + centered - cal_x_prev)
            cal_hp_prev, cal_x_prev = hp, centered
            cal_env = (1.0 - EMA_ALPHA)*cal_env + EMA_ALPHA*abs(hp)
            cal_env_vals.append(cal_env)

        if len(cal_env_vals) >= 20:
            ENV0 = float(np.mean(cal_env_vals))
            STD0 = float(np.std(cal_env_vals))
            self.BASELINE_ENV = ENV0
            self.AMP_NORM_MAX = max(3.0, ENV0 * 5.0)
            self.floor_runtime = max(PEAK_FLOOR_BASE, 0.6*ENV0 + 1.0*max(0.05, 0.20*ENV0))
            print(f"[CAL] ENV0={ENV0:.2f} STD0={STD0:.2f} -> AMP_NORM_MAX={self.AMP_NORM_MAX:.2f} FLOOR={self.floor_runtime:.2f}")
        else:
            self.BASELINE_ENV = 0.6
            self.AMP_NORM_MAX = 10.0
            self.floor_runtime = PEAK_FLOOR_BASE
            print("[CAL] Not enough samples; using defaults.")

        # set running mean after calibration
        self.raw_mean = raw_mean

    def process_raw(self, raw_value: int):
        # auto-centering
        self.raw_mean = (1.0 - RAW_MEAN_ALPHA)*self.raw_mean + RAW_MEAN_ALPHA*raw_value
        centered = float(abs(raw_value - self.raw_mean))

        # high-pass
        hp = HP_A * (self.hp_prev + centered - self.x_prev)
        self.hp_prev = hp
        self.x_prev  = centered

        # envelope
        env_in = abs(hp)
        self.envelope = (1.0 - EMA_ALPHA)*self.envelope + EMA_ALPHA*env_in

        # adaptive normalization peak
        if AMP_AUTO:
            self.env_peak_track = max(self.envelope, self.env_peak_track * DECAY_PEAK)

        # crossing-based peak counting
        floor_now = self.floor_runtime
        ts = time.time()
        if not self.above_floor and self.envelope > floor_now:
            self.above_floor = True
        elif self.above_floor and self.envelope < floor_now:
            if (ts - self.last_cross_ts) > MIN_PEAK_INTERVAL:
                self.peaks += 1
                self.last_cross_ts = ts
            self.above_floor = False

        # accumulate for window
        self.env_sum += self.envelope
        self.env_cnt += 1

    def end_window_and_decide(self):
        now = time.time()
        win_dt = now - self.win_t0
        if win_dt < WINDOW_SEC:
            return None  # window not finished

        env_avg = (self.env_sum/self.env_cnt) if self.env_cnt > 0 else 0.0
        peak_rate_inst = self.peaks / win_dt if win_dt > 0 else 0.0
        # EMA smooth for robust band classification
        if self.peak_rate_ema is None:
            self.peak_rate_ema = peak_rate_inst
        else:
            self.peak_rate_ema = (1.0-PEAK_RATE_EMA_ALPHA)*self.peak_rate_ema + PEAK_RATE_EMA_ALPHA*peak_rate_inst
        peak_rate = self.peak_rate_ema

        # Update normalization & floor (lenient enough to catch light AM)
        self.AMP_NORM_MAX = max(3.0, float(self.env_peak_track) * 1.2)
        env_std_est = max(0.05, 0.20 * env_avg)
        self.floor_runtime = max(PEAK_FLOOR_BASE, 0.6*env_avg + 1.0*env_std_est)

        x1 = min(env_avg / self.AMP_NORM_MAX, 1.5)
        x2 = peak_rate
        y  = W1*x1 + W2*x2 + B

        # Guards
        enough_amplitude = (x1 >= MIN_X1) and (env_avg >= max(MIN_ENV_ABS, 1.5*self.BASELINE_ENV))
        in_band1 = (SIREN_MIN_HZ  <= x2 <= SIREN_MAX_HZ)
        in_band2 = (SIREN2_MIN_HZ <= x2 <= SIREN2_MAX_HZ)
        in_siren_band = (in_band1 or in_band2)
        instant_positive = (enough_amplitude and in_siren_band and (y >= 0.0))

        if instant_positive:
            self.consec_hits += 1
            self.consec_misses = 0
        else:
            self.consec_misses += 1
            if self.consec_hits > 0:
                self.consec_hits -= 1

        want_amb  = (self.consec_hits >= HITS_TO_TRIGGER)
        want_norm = (self.consec_misses >= MISSES_TO_CLEAR)

        current_is_amb = (self.last_cmd == "SERVO OPEN")
        new_cmd = self.last_cmd or "SERVO CLOSE"
        if (not current_is_amb) and want_amb:
            new_cmd = "SERVO OPEN"
            self.consec_misses = 0
        elif current_is_amb and want_norm:
            new_cmd = "SERVO CLOSE"
            self.consec_hits = 0

        # Log
        print(f"[{time.strftime('%H:%M:%S')}] env_avg={env_avg:.2f} x1={x1:.2f} rate={x2:.2f}Hz y={y:.2f} "
              f"floor={self.floor_runtime:.2f} amp_ok={enough_amplitude} band={in_siren_band} "
              f"(b1={in_band1}, b2={in_band2}) pos={instant_positive} "
              f"hits={self.consec_hits} miss={self.consec_misses} -> {new_cmd}")

        # Reset window accumulators
        self.win_t0 = now
        self.env_sum = 0.0
        self.env_cnt = 0
        self.peaks   = 0

        return new_cmd


# ================== Hardware run ==================

def run_hardware():
    ser = open_serial()
    det = SirenDetector()
    det.calibrate_quiet(ser=ser, duration_s=CALIB_SECS)

    try:
        while True:
            try:
                line = ser.readline().decode(errors="ignore")
            except Exception:
                line = ""
            if line:
                pz = parse_line(line)
                if pz:
                    _t, raw = pz
                    det.process_raw(raw)

            cmd = det.end_window_and_decide()
            if cmd is not None and (cmd != det.last_cmd) and (time.time() - det.last_cmd_time > DEBOUNCE_SEC):
                try:
                    ser.write((cmd + "\n").encode())
                    lcd = f"LCD {'Normal Flow' if cmd=='SERVO CLOSE' else 'Ambulance!!'}\n"
                    ser.write(lcd.encode())
                except Exception as e:
                    print(f"[WARN] serial write failed: {e}")
                det.last_cmd = cmd
                det.last_cmd_time = time.time()
    except KeyboardInterrupt:
        print("[INFO] Bye.")
        try:
            ser.write(b"LCD Stopped|Goodbye")
        except Exception:
            pass


# ================== Mock generator & tests ==================

def mock_stream_generator(fs_hz=400.0, am_hz=None, duration=(5,6,5)):

    t_ms = 0
    dt_ms = int(1000.0/fs_hz)
    T1, T2, T3 = duration
    baseline = 700

    # Quiet 1
    for _ in range(int(T1*fs_hz)):
        noise = int(np.clip(np.random.normal(0, 3), -20, 20))
        raw = baseline + noise
        yield f"{t_ms},{raw}"
        t_ms += dt_ms

    # Middle phase (siren or quiet)
    for n in range(int(T2*fs_hz)):
        if am_hz is None:
            am = 0
        else:
            t = n / fs_hz
            am = int(40 * (0.5*(1+math.sin(2*math.pi*am_hz*t))))  # 0..40
        noise = int(np.clip(np.random.normal(0, 4), -25, 25))
        raw = baseline + am + noise
        yield f"{t_ms},{raw}"
        t_ms += dt_ms

    # Quiet 2
    for _ in range(int(T3*fs_hz)):
        noise = int(np.clip(np.random.normal(0, 3), -20, 20))
        raw = baseline + noise
        yield f"{t_ms},{raw}"
        t_ms += dt_ms


def run_mock_tests():
    # Test 1: classic ~1 Hz siren should CLOSE then re-OPEN
    gen1 = mock_stream_generator(am_hz=1.0)
    def r1():
        try: return next(gen1)
        except StopIteration: return ""
    det1 = SirenDetector(); det1.calibrate_quiet(mock_reader=r1, duration_s=CALIB_SECS)
    gen1b = mock_stream_generator(am_hz=1.0)
    saw_close_1 = False; saw_reopen_1 = False
    while True:
        try: line = next(gen1b)
        except StopIteration: break
        p = parse_line(line)
        if not p: continue
        _t, raw = p
        det1.process_raw(raw)
        c = det1.end_window_and_decide()
        if c is not None:
            if c == "SERVO CLOSE": saw_close_1 = True
            if saw_close_1 and c == "SERVO OPEN": saw_reopen_1 = True

    # Test 2: fast ~3 Hz siren should CLOSE then re-OPEN (second band)
    gen2 = mock_stream_generator(am_hz=3.0)
    def r2():
        try: return next(gen2)
        except StopIteration: return ""
    det2 = SirenDetector(); det2.calibrate_quiet(mock_reader=r2, duration_s=CALIB_SECS)
    gen2b = mock_stream_generator(am_hz=3.0)
    saw_close_2 = False; saw_reopen_2 = False
    while True:
        try: line = next(gen2b)
        except StopIteration: break
        p = parse_line(line)
        if not p: continue
        _t, raw = p
        det2.process_raw(raw)
        c = det2.end_window_and_decide()
        if c is not None:
            if c == "SERVO CLOSE": saw_close_2 = True
            if saw_close_2 and c == "SERVO OPEN": saw_reopen_2 = True

    # Test 3: no siren at all (quiet) ⇒ should never CLOSE
    gen3 = mock_stream_generator(am_hz=None)
    det3 = SirenDetector(); det3.calibrate_quiet(mock_reader=lambda: next(gen3, ""), duration_s=CALIB_SECS)
    gen3b = mock_stream_generator(am_hz=None)
    saw_close_3 = False
    while True:
        try: line = next(gen3b)
        except StopIteration: break
        p = parse_line(line)
        if not p: continue
        _t, raw = p
        det3.process_raw(raw)
        c = det3.end_window_and_decide()
        if c == "SERVO CLOSE": saw_close_3 = True

    # Test 4: out-of-band fast AM (e.g., 5 Hz) ⇒ should NOT CLOSE
    gen4 = mock_stream_generator(am_hz=5.0)
    det4 = SirenDetector(); det4.calibrate_quiet(mock_reader=lambda: next(gen4, ""), duration_s=CALIB_SECS)
    gen4b = mock_stream_generator(am_hz=5.0)
    saw_close_4 = False
    while True:
        try: line = next(gen4b)
        except StopIteration: break
        p = parse_line(line)
        if not p: continue
        _t, raw = p
        det4.process_raw(raw)
        c = det4.end_window_and_decide()
        if c == "SERVO CLOSE": saw_close_4 = True

    print("[TEST] 1Hz -> close:", saw_close_1, "reopen:", saw_reopen_1)
    print("[TEST] 3Hz -> close:", saw_close_2, "reopen:", saw_reopen_2)
    print("[TEST] quiet -> close:", saw_close_3)
    print("[TEST] 5Hz (out-of-band) -> close:", saw_close_4)

    ok = True
    if not saw_close_1 or not saw_reopen_1:
        print("[TEST FAIL] 1Hz phase behavior wrong."); ok=False
    if not saw_close_2 or not saw_reopen_2:
        print("[TEST FAIL] 3Hz phase behavior wrong."); ok=False
    if saw_close_3:
        print("[TEST FAIL] Quiet-only stream incorrectly CLOSED."); ok=False
    if saw_close_4:
        print("[TEST FAIL] 5Hz out-of-band incorrectly CLOSED."); ok=False

    if not ok:
        sys.exit(1)
    print("[TEST PASS] All tests passed.")


# ================== Main ==================
if __name__ == "__main__":
    if args.mock:
        run_mock_tests()
    else:
        run_hardware()
