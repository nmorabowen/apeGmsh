### Viewer: line-diagram build counters marked as test hooks

The 3-D line-diagram build counter accessors in `state/lineDiagram3D.ts` now carry `// test hook:` markers citing the production increment, so the dead-code scan can classify them once the re-export blind spot (#3214) is fixed. No behaviour change.
