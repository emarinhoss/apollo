BATCHES="1 4 16 64"; TFRAMES=2; END=4.2e-6; FRAMES=21; DEVICE=gpu
# What is written is sent back however this ends, a cut at the limit included:
# job.sh sends the files at the top of $OUT, and the sweep writes in a folder under it.
keep() { cp "$OUT"/sweep/plan.json "$OUT"/sweep/batch_*.jsonl "$OUT"/ 2>/dev/null; }
trap keep EXIT
trap 'exit 124' TERM
"$PY" -m apollo.sweep.throughput run "$OUT" --device $DEVICE --batches $BATCHES --frames $TFRAMES; echo "throughput $? $(date -u +%T)" >&3
"$PY" -m apollo.sweep.throughput show "$OUT"
"$PY" -m apollo.sweep.column plan "$OUT/sweep" --gauss 30 60 120 160 --resistivity 3e-5 5.03e-5 --batch 4 --end $END --frames $FRAMES && "$PY" -m apollo.sweep.column run "$OUT/sweep" --device $DEVICE; echo "sweep $? $(date -u +%T)" >&3
