set -e
python3 build.py list > jobs.txt
xargs -P "$CORES" -I{} sh -c 'mkdir -p w/{} && cd w/{} && python3 ../../build.py {} > log.txt 2>&1 || { echo FAILED {}; tail -40 log.txt; }' < jobs.txt
python3 build.py collect
