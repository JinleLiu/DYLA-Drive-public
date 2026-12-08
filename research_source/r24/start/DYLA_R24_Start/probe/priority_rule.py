"""One-shot policy on the original five options. Input fields are available online.
IDs follow the frozen R8 schema: 0 native PDM, 1 SMOOTH, 2 ADVANCE, 3 YIELD, 4 PLUTO.
confirmed_no_added_contact and distinct are the R22 causal, before-action flags.
"""
def choose(native, eligible, physical_groups, protected, consumed,
           confirmed_no_added_contact, distinct, priority=(1, 0)):
    if consumed or protected or len(physical_groups) < 2:
        return native, consumed
    for mode in priority:
        if mode not in eligible:
            continue
        if mode == native:
            return native, True
        if confirmed_no_added_contact[mode] and distinct[mode]:
            return mode, True
    return native, True
