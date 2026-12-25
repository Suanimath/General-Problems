#!/bin/sh
set -eu
cd "$(dirname "$0")"
${CXX:-g++} -std=c++17 -O3 -Wall -Wextra -fPIC -ffp-contract=off -shared trace.cpp solver.cpp -o libtrace.so
