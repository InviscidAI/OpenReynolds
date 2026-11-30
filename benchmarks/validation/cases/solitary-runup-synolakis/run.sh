set -e
# tag H/d depth(m) end(t*) grid-factor ; every run is serial, run side by side
go() { mkdir -p ../g$1 && cp build.py vof.py ../g$1/ && (cd ../g$1 && mkdir -p out && python3 build.py "$@" > log.build 2>&1 || { tail -60 log.build; touch failed; }) & }
go a0 0.0185 0.30 72 0.45
go a1 0.0185 0.30 72 0.67
go a2 0.0185 0.30 72 1.0
go b1 0.047 0.30 55 0.67
go b2 0.047 0.30 55 1.0
go c1 0.3 0.15 60 0.67
go c2 0.3 0.15 60 1.0
go c3 0.3 0.15 60 1.5
wait
python3 collect.py a0 a1 a2 b1 b2 c1 c2 c3
