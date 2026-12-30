#!/usr/bin/env bash
set -eu
exec "$1" bazel/linked_scene_test.mjs web_dist --fixture
