#!/bin/bash
# Lancement direct depuis le Terminal (journal visible)
exec /bin/bash "$(cd "$(dirname "$0")" && pwd)/tools/launch.sh"
