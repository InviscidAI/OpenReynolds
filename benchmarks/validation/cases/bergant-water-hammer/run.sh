set -e
mkdir -p w
printf '400 48\n200 34\n100 24\n' | xargs -P 3 -L1 sh -c 'mkdir -p w/$0 && cd w/$0 && python3 ../../build.py $0 $1 > log.txt 2>&1 || { echo FAILED $0; tail -40 log.txt; }'
python3 build.py collect
