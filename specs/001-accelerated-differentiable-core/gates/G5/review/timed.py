"""Gate G5 review: a command's exit status, its seconds and the most memory its processes held.

    python3 specs/001-accelerated-differentiable-core/gates/G5/review/timed.py COMMAND [ARGUMENT ...]

The container the review ran in has no /usr/bin/time. This runs the command, then
prints one line, `exit N seconds S max_rss_MB M`, and exits with the command's
status. M is the largest resident size of any one process the command started, as
the system counts it (ru_maxrss of the children, in MiB).
"""
import resource
import subprocess
import sys
import time

began = time.time()
status = subprocess.run(sys.argv[1:]).returncode
most = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
print(f'exit {status} seconds {time.time() - began:.1f} max_rss_MB {most:.0f}', flush=True)
sys.exit(status)
