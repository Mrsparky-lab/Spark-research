#!/bin/bash
S=~/p11d/src/Strata/terminal/.venv/bin
for d in relic-up PolyStrata; do
  cd ~/p11d/src/$d
  PATH="$S:/usr/local/cuda/bin:$PATH" PYTHON="$S/python" ARCHS=121 BUILD_VISION=0 JOBS=10 sh engine/spark/build_engine.sh > ~/p11d/build-$d.log 2>&1 && echo "$d BUILD OK" >> ~/p11d/build-others.log || echo "$d BUILD FAILED" >> ~/p11d/build-others.log
done
