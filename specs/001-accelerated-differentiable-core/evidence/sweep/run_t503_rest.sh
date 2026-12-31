# The second job: what run_t503.sh had not reached when the first was cut at its limit.
# Run from the repository's root at 579d251, the commit the sweep was planned at, with
# this file outside the checkout. HELD names a folder holding the first job's plan.json,
# batch_0000.jsonl and mesh_of_plan.py. batch-64 is left out.
H=2.5e-3; TFRAMES=2; END=4.2e-6; FRAMES=21; DEVICE=gpu
send() {
  echo "FILE $1 $(wc -c < "$2") bytes sha256 $(sha256sum < "$2" | cut -d' ' -f1)" >&3
  echo "BEGIN $1" >&3; gzip -9 -c "$2" | base64 -w 76 >&3; echo "END $1" >&3
}
say() { echo "$1 $(date -u +%T)" >&3; }
item() {
  say "start $1"
  "$PY" -m apollo.sweep.throughput item "$OUT/items/$1.json" "$1" --device $DEVICE --frames $TFRAMES --h $H
  say "end $1 status $?"
  [ ! -f "$OUT/items/$1.json" ] || send "tp-$1.json" "$OUT/items/$1.json"
}
new() {
  for f in "$OUT"/sweep/plan.json "$OUT"/sweep/batch_*.jsonl; do
    if [ -f "$f" ] && [ ! -e "$f.sent" ]; then send "$(basename "$f")" "$f"; : > "$f.sent"; say "sent $(basename "$f")"; fi
  done
}
sweep() {
  say "start sweep"
  "$PY" -m apollo.sweep.column run "$OUT/sweep" --device $DEVICE &
  job=$!
  while kill -0 $job 2>/dev/null; do sleep 5; new; done
  wait $job; status=$?; say "end sweep status $status"; new
  # the batches' own times (gates/G5.md, action 1); the first job's batch is not in it
  [ ! -f "$OUT/sweep/log.jsonl" ] || send log.jsonl "$OUT/sweep/log.jsonl"
}
mkdir -p "$OUT/items" "$OUT/sweep"
cp "$HELD/plan.json" "$HELD/batch_0000.jsonl" "$OUT/sweep/"
: > "$OUT/sweep/plan.json.sent"; : > "$OUT/sweep/batch_0000.jsonl.sent"
PYTHONPATH=. "$PY" "$HELD/mesh_of_plan.py" "$OUT/sweep" $H; say "mesh status $?"
sweep
refused=$status
for i in batch-16 forward reverse; do item "$i"; done
# A refusal (status 2) is a machine that is not the first one's: the whole sweep again.
if [ $refused = 2 ]; then
  say "resume refused, planning the sweep again"
  rm -rf "$OUT/sweep"
  "$PY" -m apollo.sweep.column plan "$OUT/sweep" --gauss 30 60 120 160 --resistivity 3e-5 5.03e-5 --batch 4 --end $END --frames $FRAMES --h $H
  sweep
fi
