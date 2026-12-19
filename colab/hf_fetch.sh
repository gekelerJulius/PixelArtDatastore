#!/bin/sh
# hf_stage.sh's download worker: DEST URL SHA256 -> /content/dl/DEST, checked against HF's sha256 as it lands (still in
# the page cache). A transfer cut off mid-stream resumes where it stopped (curl's --retry does not resume one: four of
# 184 files arrived short on 2026-12-19), a file whose hash is wrong is fetched again whole, and a file already there
# and right is kept, so a staging run can be repeated on the same VM. SHA256 "-": fetched once, unchecked.
f=/content/dl/$1; url=$2; sha=$3
mkdir -p "$(dirname "$f")"
ok() { [ -s "$f" ] && echo "$sha  $f" | sha256sum -c --quiet --status; }
if [ "$sha" = - ]; then curl -sfL --retry 5 -o "$f" "$url" && exit 0; echo "FAIL $1" >> /content/dl_fail.txt; exit 1; fi
for i in 1 2 3 4 5 6; do
  ok && exit 0
  [ "$i" -gt 2 ] && : > "$f"  # resumed twice and still wrong: the bytes there may be bad, so start over
  curl -sfL --retry 5 --retry-all-errors -C - -o "$f" "$url" || sleep $((i * 5))
done
ok && exit 0
echo "FAIL $1" >> /content/dl_fail.txt; exit 1
