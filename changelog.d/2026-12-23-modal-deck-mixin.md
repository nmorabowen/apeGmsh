### CHANGED — the modal-deck procedures moved out of `apesees.py` (program slice #3497)

`apeSees.modal_deck`, its constraint-handler guard and its ARPACK half now live in `procedures/_modal_deck.py` as `_ModalDeckMixin`, a base of `apeSees`, together with `_fem_has_contacts` and `_fem_has_equation_ties`. The bodies are moved verbatim apart from one relative-import level. No behaviour change.
