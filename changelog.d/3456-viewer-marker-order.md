### Fixed (viewer): node markers and Gauss markers no longer swap places after a theme switch

In apeGmshViewer, a Gauss marker at a beam end sits exactly on its node's marker, and whichever was built last covered the
other. With both cards on, switching the theme to light and back put the white node markers over the amber Gauss markers
([#3456](https://github.com/nmorabowen/apeGmsh/issues/3456)). The Gauss markers now always draw over the node markers, and
the node markers over the mesh, whatever was switched before. Picking is unchanged.
