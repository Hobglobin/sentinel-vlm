#!/usr/bin/env bash
# Download SEN12MS from mediaTUM (https://mediatum.ub.tum.de/1474000) into data/raw/sen12ms.
# The FTP username/password below are the PUBLIC credentials published by mediaTUM for this
# dataset; they are not secrets.
# The server caps each connection at about 20 MB/s, so large archives are fetched as 1 GB byte
# ranges in parallel (PAR connections), assembled in order, then verified with SHA-512.
# Total download: about 420 GB. Re-running resumes: finished segments and archives are kept.
set -euo pipefail
cd "$(dirname "$0")/.."
D=data/raw/sen12ms
FTP=ftp://m1474000:m1474000@dataserv.ub.tum.de
CH=1000000000
PAR=${PAR:-14}
mkdir -p $D/parts
for f in checksums.sha512 seasons.csv SupportingDocument.txt; do
  [ -s $D/$f ] || curl -s "$FTP/$f" -o $D/$f
done
ARCH=""
for s in ROIs1158_spring ROIs1868_summer ROIs1970_fall ROIs2017_winter; do
  for m in lc s1 s2; do ARCH="$ARCH ${s}_${m}"; done
done
jobs=$D/parts/jobs.txt; : > $jobs
for f in $ARCH; do
  t=$D/$f.tar.gz
  S=$(curl -sI $FTP/$f.tar.gz | awk 'tolower($1)=="content-length:"{print $2}' | tr -d '\r')
  P=$(stat -c %s $t 2>/dev/null || echo 0)
  k=0
  for ((a=P; a<S; a+=CH)); do
    b=$(( a+CH-1 < S-1 ? a+CH-1 : S-1 ))
    printf "%s %s %d %d %d\n" $f $(printf %04d $k) $a $b $((b-a+1)) >> $jobs; k=$((k+1))
  done
done
seg() {  # file index start end length
  local out=$D/parts/$1.$2
  for try in 1 2 3 4 5 6; do
    [ -f $out ] && [ "$(stat -c %s $out)" -eq "$5" ] && return 0
    curl -s -r $3-$4 $FTP/$1.tar.gz -o $out
  done
  echo "SEGMENT FAILED $1 $2"; return 1
}
export -f seg; export D FTP
echo "$(wc -l < $jobs) segments to fetch, $PAR in parallel"
xargs -P $PAR -L 1 bash -c 'seg "$0" "$1" "$2" "$3" "$4"' < $jobs
for f in $ARCH; do
  n=$(grep -c "^$f " $jobs || true)
  [ "$n" -gt 0 ] || continue
  have=$(ls $D/parts/$f.* 2>/dev/null | wc -l)
  [ "$n" -eq "$have" ] || { echo "missing segments for $f ($have/$n)"; exit 1; }
  cat $(ls $D/parts/$f.* | sort) >> $D/$f.tar.gz && rm $D/parts/$f.*
done
cd $D && grep -E "($(echo $ARCH | tr ' ' '|'))\.tar\.gz" checksums.sha512 | sha512sum -c -
