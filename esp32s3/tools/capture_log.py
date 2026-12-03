"""Save the benchmark output to a file.
Usage (ESP-IDF PowerShell, after flashing):  python tools\\capture_log.py COM7 log_multiseed.txt
The script resets the board itself and reconnects automatically if the USB port drops during reset.
If nothing appears within ~15 s, press RST once. It stops by itself when the board prints DONE."""
import sys, time, serial
port, out = sys.argv[1], sys.argv[2]
KEEP = ("INFO", "HDR", "RES", "ERR", "DONE", "ENERGY", "IDLE")

def open_port():
    while True:
        try:
            return serial.Serial(port, 115200, timeout=1)
        except serial.SerialException:
            time.sleep(0.5)          # port not back yet after reset; try again

s = open_port()
try:                                  # reset the board (same RTS pulse that esptool uses)
    s.dtr = False; s.rts = True; time.sleep(0.2); s.rts = False
except Exception:
    pass
print(f"Connected to {port}. Waiting for the benchmark (about 10 minutes) ...")
t0 = time.time(); last = time.time(); hinted = False
with open(out, "w") as f:
    while time.time() - t0 < 3600:
        try:
            raw = s.readline()
        except (serial.SerialException, OSError):
            try: s.close()
            except Exception: pass
            time.sleep(0.5); s = open_port(); continue
        if not raw:
            if not hinted and time.time() - last > 15:
                print("No output yet - press the RST button on the board once."); hinted = True
            continue
        last = time.time()
        line = raw.decode(errors="replace").rstrip()
        if line.startswith(KEEP):
            print(line); f.write(line + "\n"); f.flush()
            if line.startswith("DONE"): break
print("saved", out)
