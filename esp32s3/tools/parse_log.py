"""Turn the serial log into a CSV: python parse_log.py log.txt results_esp32s3.csv"""
import sys, csv
rows = [l.strip().split(",")[1:] for l in open(sys.argv[1], encoding="utf-8", errors="ignore") if l.startswith("RES,")]
hdr = ["name","input_type","model_bytes","arena_used_bytes","lat_median_us","lat_min_us","lat_max_us","acc_subset","agree_with_host"]
with open(sys.argv[2], "w", newline="") as f: w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
for r in rows: print(r)
