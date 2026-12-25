#!/bin/sh
set -eu
cd "$(dirname "$0")"
${CXX:-g++} -std=c++17 -O3 -Wall -Wextra -ffp-contract=off -fPIC -shared transport.cpp shape.cpp -o libtransport.so
