# cores.sh FIRST_CORE LAST_CORE : "cores banks" without the memory bank that has under 4 GB free.
# The file system client locks 16 GB into one bank per node. The kernel then spins on the four
# cores of that bank, and a run that uses them waits for it and slows down fifty times.
c=""; b=""
for k in $(seq $(($1/4)) $(($2/4))); do
  free=$(awk '/MemFree/{print $4}' /sys/devices/system/node/node$k/meminfo)
  [ "$free" -gt 4000000 ] && { c="$c,$((4*k))-$((4*k+3))"; b="$b,$k"; }
done
echo ${c#,} ${b#,}
