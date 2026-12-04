### apeGmshViewer: `verify_move.mjs`, the TypeScript move proof

New `apeGmshViewer/scripts/verify_move.mjs --base <rev> --head <rev|WORKTREE> <paths>` compares top-level declarations (members of a class as separate entries) between two revisions with comments, whitespace and imports stripped, so splits of the viewer's large files can be proven pure moves (VR0).
