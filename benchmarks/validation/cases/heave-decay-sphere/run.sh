set -e
go() { mkdir -p ../g$1 && cp build.py vof.py ../g$1/ && (cd ../g$1 && mkdir -p out && python3 build.py $2 $3 $4 > log.build 2>&1 || { tail -60 log.build; touch failed; }) & }
go a1 0.030 0.7 6.1
go a2 0.030 1.0 6.1
go b1 0.090 0.7 6.1
go b2 0.090 1.0 6.1
go c1 0.150 0.5 6.1
go c2 0.150 0.7 6.1
go c3 0.150 1.0 6.1
wait
python3 collect.py a1 a2 b1 b2 c1 c2 c3
