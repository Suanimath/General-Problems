#!/bin/sh
set -eu
cd "$(dirname "$0")"
${CXX:-g++} -std=c++17 -O3 -Wall -Wextra -fPIC -ffp-contract=off -DDG_OPTICS -shared ../joint_design/rays.cpp -o libdg.so
${CXX:-g++} -std=c++17 -O3 -Wall -Wextra -fPIC -ffp-contract=off -shared catalog_tree.cpp -o libcatalog.so
${CXX:-g++} -std=c++17 -O3 -Wall -Wextra -fPIC -ffp-contract=off -shared wave.cpp -o libwave.so
${CXX:-g++} -std=c++17 -O3 -Wall -Wextra -fPIC -ffp-contract=off -shared bundle.cpp -o libbundle.so
