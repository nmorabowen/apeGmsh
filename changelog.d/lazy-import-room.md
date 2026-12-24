### Internal: 17 function-level imports moved to the top of their modules

Each of these functions imported from a module that the file already imported at the
top, so the names now come in with that import. No behaviour changes. The lazy-import
ratchet goes from 495 of 723 sites to 478 of 706, so a module with eager imports can
be deleted without failing it (#3504).
