#!/bin/bash
set -e
cd ~/p11d/src/Strata
python3 -m venv terminal/.venv
terminal/.venv/bin/pip -q install -r terminal/requirements.txt -r terminal/requirements-build.txt
PATH="$PWD/terminal/.venv/bin:/usr/local/cuda/bin:$PATH" PYTHON="$PWD/terminal/.venv/bin/python" ARCHS=121 BUILD_VISION=0 JOBS=12 sh engine/spark/build_engine.sh
echo BUILD OK
