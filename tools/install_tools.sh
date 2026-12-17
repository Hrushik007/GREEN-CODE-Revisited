#!/bin/bash
set -euo pipefail
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$T/node" "$T/jdk" "$T/javatuples"
curl -fsSL https://nodejs.org/dist/v20.18.1/node-v20.18.1-linux-x64.tar.xz | tar -xJ -C "$T/node"
curl -fsSL "https://github.com/adoptium/temurin21-binaries/releases/download/jdk-21.0.13.1%2B2/OpenJDK21U-jdk_x64_linux_hotspot_21.0.13.1_2.tar.gz" | tar -xz -C "$T/jdk"
curl -fsSL -o "$T/javatuples/javatuples-1.2.jar" https://repo1.maven.org/maven2/org/javatuples/javatuples/1.2/javatuples-1.2.jar
echo "2eda5b19d9820e1cc2f69fcd01639a715a673c11f8507e3d1ed593cf765d5e0a  $T/javatuples/javatuples-1.2.jar" | sha256sum -c -
"$T/node/node-v20.18.1-linux-x64/bin/node" --version
"$T/jdk/jdk-21.0.13.1+2/bin/java" -version 2>&1 | head -1
