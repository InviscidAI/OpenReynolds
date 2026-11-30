set -e
go() { mkdir -p ../g$1 && cp build.py vof.py ../g$1/ && (cd ../g$1 && mkdir -p out && python3 build.py $2 $3 $4 $5 > log.build 2>&1 || { tail -60 log.build; touch failed; }) & }
# pass 1, coarse, outlet at the measured level; pass 2 with the outlet corrected once so that the level at x = 0.805 m is the measured one
go f0 free 0.008 20
go s0 submerged 0.008 20
wait
go f1 free 0.008 20 ../gf0/out/info.json
go f2 free 0.006 20 ../gf0/out/info.json
go f3 free 0.0045 20 ../gf0/out/info.json
go s1 submerged 0.008 20 ../gs0/out/info.json
go s2 submerged 0.006 20 ../gs0/out/info.json
go s3 submerged 0.0045 20 ../gs0/out/info.json
wait
python3 collect.py f0 s0 f1 f2 f3 s1 s2 s3
