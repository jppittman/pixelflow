#!/usr/bin/env bash
set -eu
exec node bazel/linked_scene_test.mjs web_dist
