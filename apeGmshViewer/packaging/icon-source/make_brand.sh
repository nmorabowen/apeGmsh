#!/usr/bin/env bash
# Rebuild the in-app Ladruño artwork in src/renderer/brand/:
#   ladruno-spin.webp  48 frames of a turntable (7.5° apart), 160 px each, in one strip:
#                      the start screen's spinning block (style.css .empty-mark)
#   ladruno-mark.webp  the block as the app icon shows it, 96 px tall: the viewport's
#                      corner mark once a model is open (style.css #brand-mark)
#
# usage: packaging/icon-source/make_brand.sh LADRUNO.stl
# needs: python with pyvista (offscreen), ImageMagick 7 (`magick`)
set -euo pipefail
stl=${1:?usage: make_brand.sh LADRUNO.stl}
here=$(cd "$(dirname "$0")" && pwd)
out="$here/../../src/renderer/brand"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
mkdir -p "$out"

frames=()
for i in $(seq 0 47); do
  az=$(python -c "print(-45 + $i * 7.5)")
  f=$(printf '%s/f%02d.png' "$tmp" "$i")
  python "$here/render_ladruno.py" "$stl" "$f" "#c8643c" "$az" 40 --size 320 >/dev/null
  frames+=("$f")
done
# Every frame keeps the same framing (one camera distance), so the strip is not trimmed.
magick "${frames[@]}" -resize 160x160 +append -define webp:alpha-quality=100 -quality 88 "$out/ladruno-spin.webp"

python "$here/render_ladruno.py" "$stl" "$tmp/mark.png" "#c8643c" -45 55 --size 512 >/dev/null
magick "$tmp/mark.png" -trim +repage -resize x96 -define webp:lossless=true "$out/ladruno-mark.webp"
ls -l "$out"
