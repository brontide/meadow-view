#!/bin/bash
# Usage: build.sh SOURCE OUTPUT

set -euxo pipefail

flags=(-O3 -Wall -Wextra -Werror -shared -fPIC)

# round the same way on every CPU
flags+=(-ffp-contract=off)

# Intel CPUs up to Comet Lake run jumps that cross a 32 byte boundary slowly
if [[ "$(uname -m)" == "x86_64" ]]; then
    flags+=(-Wa,-mbranches-within-32B-boundaries)
fi

mkdir -p "$(dirname "$2")"
# gcc instead of g++, since the C++ library is not used
gcc "${flags[@]}" -o "$2" "$1" -lm
