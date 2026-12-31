FIRST="alone batch-1 batch-4"; THEN="batch-16 batch-64 forward reverse"; TFRAMES=2; END=4.2e-6; FRAMES=21; H=2.5e-3; DEVICE=gpu
# Every result goes into the job's log (descriptor 3) as soon as it is there, in the form
# from_transcript.py rebuilds: a job that is cut or cancelled has lost what it was on.
# The first job, of 2026-12-31, was stopped after 23 minutes and had sent nothing back.
# Nothing is written at the top of $OUT, so job.sh sends nothing a second time.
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
mkdir -p "$OUT/items"
for i in $FIRST; do item "$i"; done
# the dataset before the larger batches: it is the part that cannot be estimated
"$PY" -m apollo.sweep.column plan "$OUT/sweep" --gauss 30 60 120 160 --resistivity 3e-5 5.03e-5 --batch 4 --end $END --frames $FRAMES --h $H
say "start sweep"
"$PY" -m apollo.sweep.column run "$OUT/sweep" --device $DEVICE &
sweep=$!
while kill -0 $sweep 2>/dev/null; do sleep 5; new; done
wait $sweep; say "end sweep status $?"; new
for i in $THEN; do item "$i"; done
