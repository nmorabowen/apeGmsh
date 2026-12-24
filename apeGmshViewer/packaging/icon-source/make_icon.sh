#!/usr/bin/env bash
# Rebuild packaging/icon.png: the Ladruño block in terracotta, seen from above
# onto its twisted (hyperbolic-paraboloid) top, on a warm sand tile.
#
# usage: packaging/icon-source/make_icon.sh LADRUNO.stl
# needs: python with pyvista (offscreen), ImageMagick 7 (`magick`)
set -euo pipefail
stl=${1:?usage: make_icon.sh LADRUNO.stl}
here=$(cd "$(dirname "$0")" && pwd)
out="$here/../icon.png"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT

python "$here/render_ladruno.py" "$stl" "$tmp/model.png" "#c8643c" -45 55 --size 1024

magick -size 1024x1024 radial-gradient:"#f6ead8"-"#d9c6a8" \
  \( -size 1024x1024 xc:none -fill white -draw "roundrectangle 0,0 1023,1023 224,224" \) \
  -compose copy-opacity -composite -compose over \
  \( "$tmp/model.png" -trim +repage -resize 740x740 \
     \( +clone -background black -shadow 55x22+0+26 \) +swap -background none -layers merge +repage \) \
  -gravity center -composite -depth 8 "$out"
echo "$out"
