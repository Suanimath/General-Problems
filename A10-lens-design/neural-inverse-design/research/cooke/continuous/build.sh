#!/bin/sh
set -eu
cd "$(dirname "$0")"
${CXX:-g++} -std=c++20 -O3 -Wall -Wextra -fPIC -ffp-contract=off -shared radial.cpp -o libradial.so
${CXX:-g++} -std=c++20 -O3 -Wall -Wextra -fPIC -ffp-contract=off -shared poly.cpp -o libpoly.so
