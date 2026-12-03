# ESP32-S3 on-device benchmark for the PQD compression paper

**Measurements used in the paper (Table 8, Fig. 11):**
- `log_multiseed.txt` / `results_multiseed.csv`: all 55 models (11 variants × seeds 42–46). `main/CMakeLists.txt` currently builds this set from `main/models_multiseed.cc`.
- `multiseed_summary.csv`: mean over seeds per variant.
- `log_espnn.txt` / `results_espnn.csv`: the earlier seed-42 run (11 models, `main/models.cc`); identical latencies.
- `tools/capture_log.py COM7 log.txt` saves the serial output automatically (reconnects if the native USB port resets).
- `tools/make_multiseed_arrays.py` regenerates `main/models_multiseed.cc` from `../models/` and the 160 test signals in `main/testdata.cc`.


This project runs the **same `.tflite` files evaluated in the paper** on an ESP32-S3-N16R8 with TensorFlow Lite Micro (Espressif `esp-tflite-micro`, ESP-NN optimised kernels). For each model it measures:

| Quantity | How it is measured |
|---|---|
| Inference latency | `esp_timer` around `Invoke()` only; 10 warm-up runs, then the median, minimum and maximum of 100 runs |
| RAM for tensors | `MicroInterpreter::arena_used_bytes()` (exact bytes used in the tensor arena) |
| Model flash | size of the `.tflite` array (bytes) |
| Whole-firmware flash | `idf.py size` |
| On-device correctness | predictions on 160 test signals (10 per class, 20 dB set): accuracy, and agreement with the host TFLite interpreter |
| Energy (optional) | USB power meter: average current during 20 s of continuous inference vs. 20 s idle |

Models included: `cnn_fp32, cnn_ptq_int8, cnn_qat_int8, cnn_sp50, cnn_sp50_qat, cnn_sp75_qat, cnn_up75, ccanet_fp32, ccanet_ptq_int8, ccanet_qat_int8, ccanet_sp50_qat`.

---

## Step 1 — Install ESP-IDF (one time, about 30–60 min)

1. Windows: download the **ESP-IDF Tools Installer** (offline or online) from Espressif's "Get Started" page and install **ESP-IDF v5.4 or v5.5** (esp-tflite-micro supports v5.1, v5.3, v5.4, v5.5 and v6.0).
   Linux/macOS: follow the same "Get Started" guide (`git clone -b v5.4 --recursive …`, then `./install.sh esp32s3`).
2. Open the **ESP-IDF 5.x CMD** (or PowerShell) shortcut created by the installer. Every command below is run in that window.
3. Check: `idf.py --version` should print v5.x.

## Step 2 — Connect the board

1. Your board has two USB-C ports. Use the one connected to the USB-UART chip (often labelled **COM** or **UART**). If no COM port appears, try the other port (native **USB**).
2. Windows Device Manager → *Ports (COM & LPT)* shows the port, e.g. `COM5`. If nothing appears, install the CH343/CH340 or CP210x driver, depending on the chip on your board.
3. Use a data USB cable, not a charge-only cable.

## Step 3 — Build and flash

```
cd pqd_esp32s3
idf.py set-target esp32s3
idf.py build
idf.py -p COM5 flash monitor
```
(The first build downloads `esp-tflite-micro` automatically and takes several minutes.)

If flashing fails: hold **BOOT**, press and release **RST**, release **BOOT**, then flash again.

## Step 4 — Record the results

1. In the monitor you will see `INFO`, `HDR`, then one `RES,...` line per model, then `DONE`.
2. Save the log: `idf.py -p COM5 monitor | tee log_espnn.txt` (Linux/macOS), or copy the monitor text into `log_espnn.txt`.
3. Press **Ctrl+]** to exit the monitor.
4. Convert to CSV: `python tools/parse_log.py log_espnn.txt results_espnn.csv`
5. Record firmware size: `idf.py size > size.txt`

Check: `agree_with_host` should be close to 1.0. If it is much lower for a model, send the log before using any numbers.

## Step 5 — Repeat without ESP-NN (shows the effect of optimised integer kernels)

1. Copy `managed_components/espressif__esp-tflite-micro` into a new folder `components/esp-tflite-micro` (a local copy takes priority and is not overwritten).
2. In `components/esp-tflite-micro/CMakeLists.txt`, delete the line
   `target_compile_options(${COMPONENT_LIB} PRIVATE -DESP_NN)`
3. `idf.py fullclean build flash monitor`, save as `log_ref.txt`, parse to `results_ref.csv`.

## Step 6 — Energy (optional; needs a USB power meter, e.g. UM25C, FNB48/FNB58 or an INA219 module)

1. Put the meter between the PC/5 V supply and the board's USB port.
2. In `main/main.cc` set `#define RUN_ENERGY 1`, then `idf.py build flash monitor`.
3. For each model the log prints `ENERGY_START` → 20 s continuous inference → `ENERGY_END,invokes=N` → `IDLE_START` → 20 s idle → `IDLE_END`.
4. Note the **average** current (and voltage) shown by the meter in each phase. Use the meter's averaging or logging mode, not a single reading.
5. Energy per inference: `E = V × (I_run − I_idle) × t_inference`, with `t_inference = 20 s / N`. Also report `V × I_run × t_inference` (total energy). State in the paper that the board-level current includes the USB-UART chip, LED and regulator.

## Step 7 — Send me

`results_espnn.csv`, `results_ref.csv`, `size.txt`, the raw logs, the board name and ESP-IDF version (`idf.py --version`), and the energy readings if measured. I will add a hardware table to the manuscript. **Nothing will be reported that was not measured.**

## Notes for the paper
- All measurements at 240 MHz, internal SRAM tensor arena (200 KB), PSRAM unused, Wi-Fi off.
- Latency excludes input quantisation (done once per signal, 640 multiplications).
- Unstructured-pruning models (`cnn_up75`) are stored dense, so their latency should equal FP32. This is expected and supports the paper's statement.
- `tools/make_arrays.py` regenerates `models.cc` and `testdata.cc` from the `.tflite` files (requires the paper's repository and data).
