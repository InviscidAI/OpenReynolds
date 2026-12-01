set -e
mkdir -p ../w
python3 build.py list | xargs -P $CORES -I{} bash -c 'mkdir -p ../w/{}/out && cp build.py ogrid.py ../w/{}/ && cd ../w/{} && PYTHONPATH=/w python3 build.py {} > log.build 2>&1 || { echo FAILED {}; tail -40 log.build; }'
PYTHONPATH=/w python3 build.py collect
