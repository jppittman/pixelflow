#!/usr/bin/env bash
set -euo pipefail
exec "$1" --preserve-symlinks --preserve-symlinks-main "$2" "$3"
