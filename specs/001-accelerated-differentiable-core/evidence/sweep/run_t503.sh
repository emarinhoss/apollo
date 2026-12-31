BATCHES="1 4 16 64"; TFRAMES=2; END=4.2e-6; FRAMES=21; DEVICE=gpu
"$PY" -m apollo.sweep.throughput run "$OUT/tp" --device $DEVICE --batches $BATCHES --frames $TFRAMES; echo "throughput $? $(date -u +%T)" >&3
for f in "$OUT"/tp/*.json; do cp "$f" "$OUT/tp-$(basename "$f")"; done
"$PY" -m apollo.sweep.column plan "$OUT/sweep" --gauss 30 60 120 160 --resistivity 3e-5 5.03e-5 --batch 4 --end $END --frames $FRAMES && cp "$OUT/sweep/plan.json" "$OUT/plan.json" && "$PY" -m apollo.sweep.column run "$OUT/sweep" --device $DEVICE; echo "sweep $? $(date -u +%T)" >&3
cat "$OUT"/sweep/batch_*.jsonl > "$OUT/dataset.jsonl"
"$PY" -m apollo.sweep.throughput show "$OUT/tp"
