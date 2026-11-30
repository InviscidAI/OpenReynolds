set -e
# one serial solve per condition, side by side, each in its own directory
python3 build.py list | xargs -P "$CORES" -I{} sh -c 'mkdir -p w/{} && cd w/{} && python3 ../../build.py {} > log 2>&1 && echo {} done || { echo {} FAILED; tail -30 log; exit 255; }'
python3 build.py collect
