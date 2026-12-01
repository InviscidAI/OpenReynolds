set -e
mkdir -p ../w
python3 build.py list | xargs -P $CORES -I{} bash -c 'mkdir -p ../w/{} && cp build.py ../w/{}/ && cd ../w/{} && python3 build.py {} > log.build 2>&1 || { echo FAILED {}; tail -40 log.build; }'
python3 build.py collect
