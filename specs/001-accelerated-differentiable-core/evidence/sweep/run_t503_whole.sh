# T503 whole, in one job at one commit (gates/G5.md, actions 1 and 14). Run from the
# repository's root, with OUT and PY set and descriptor 3 open for the results.
# Every part has a limit of its own (seconds, 1.5 times what it is expected to take on a
# T4), so that none takes another's time; the parts that are sure come first and the one
# whose time is an extrapolation, batch-64, last. A result goes out as soon as it is there.
H=2.5e-3; TFRAMES=2; END=4.2e-6; FRAMES=21; DEVICE=${DEVICE:-gpu}
send() {
  echo "FILE $1 $(wc -c < "$2") bytes sha256 $(sha256sum < "$2" | cut -d' ' -f1)" >&3
  echo "BEGIN $1" >&3; gzip -9 -c "$2" | base64 -w 76 >&3; echo "END $1" >&3
}
say() { echo "$1 $(date -u +%T)" >&3; }
item() {                  # item NAME LIMIT
  say "start $1, limit $2 s"
  timeout -k 30 "$2" "$PY" -m apollo.sweep.throughput item "$OUT/items/$1.json" "$1" --device $DEVICE --frames $TFRAMES --h $H
  say "end $1 status $?"
  [ ! -f "$OUT/items/$1.json" ] || send "tp-$1.json" "$OUT/items/$1.json"
}
new() {
  for f in "$OUT"/sweep/plan.json "$OUT"/sweep/batch_*.jsonl; do
    if [ -f "$f" ] && [ ! -e "$f.sent" ]; then send "$(basename "$f")" "$f"; : > "$f.sent"; say "sent $(basename "$f")"; fi
  done
}
sweep() {                 # sweep LIMIT: both batches
  timeout -k 30 600 "$PY" -m apollo.sweep.column plan "$OUT/sweep" --gauss 30 60 120 160 --resistivity 3e-5 5.03e-5 --batch 4 --end $END --frames $FRAMES --h $H
  say "start sweep, limit $1 s"
  timeout -k 30 "$1" "$PY" -m apollo.sweep.column run "$OUT/sweep" --device $DEVICE &
  job=$!
  while kill -0 $job 2>/dev/null; do sleep 5; new; done
  wait $job; say "end sweep status $?"; new
  [ ! -f "$OUT/sweep/log.jsonl" ] || send log.jsonl "$OUT/sweep/log.jsonl"
}
mkdir -p "$OUT/items"
item alone 300
item batch-1 200
item batch-4 350
item forward 600
item reverse 600
item batch-16 750
sweep 3600
item batch-64 2700
say done
