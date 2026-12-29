#!/bin/sh
# Build the GVFlib comparison runner. Fetches GVFlib (LGPL v3) from the ofxGVF repository
# at a fixed commit into ./ofxGVF (not part of this repository), then compiles.
set -e
cd "$(dirname "$0")"
COMMIT=1ebed670148a2277f3ed94cfa9ce4ac6582aa225
if [ ! -d ofxGVF ]; then
  git clone -q https://github.com/bcaramiaux/ofxGVF.git ofxGVF
fi
git -C ofxGVF checkout -q "$COMMIT"
c++ -O2 -std=c++11 -w -I ofxGVF/GVFlib gvflib_run.cpp ofxGVF/GVFlib/GVF.cpp -o gvflib_run
echo "built gvflib_run (GVFlib at ${COMMIT%${COMMIT#???????}})"
