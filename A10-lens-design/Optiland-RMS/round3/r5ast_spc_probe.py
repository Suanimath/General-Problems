"""Short, serial, supervised checks. Each step writes an independent record."""

import sys, traceback, time


def run(keys):
    import r5ast_spc5 as five
    import r5ast_spc_kkt as kkt
    import r5ast_spc_phase as phase
    import r5ast_spc_astig as astig
    import r5ast_spc_select as select
    import r5ast_spc_grow as grow
    import r5ast_spc_lift as lift
    import r5ast_spc_spectrum as spec
    import r5ast_spc_exchange as ex

    items = {
        "spectrum": (spec.audit, "r5ast_spc7A", "r5ast_spc7spectrum"),
        "exchange": (ex.audit, "r5ast_spc7A", "r5ast_spc7exchange"),
        "five": (five.survey, "r5ast_spc5A", "f4n1"),
        "kkt": (kkt.survey, "r5ast_spc5A", "r5ast_spc5B", "7", "1"),
        "lift": (lift.probe, "r5ast_spc7A"),
        "phase": (phase.audit, "r5ast_spc7A", "r5ast_spc7phase"),
        "astig": (astig.audit, "r5ast_spc7A", "r5ast_spc7astig"),
        "select": (select.audit, "r5ast_spc7A", "r5ast_spc7select"),
        "fivephase": (phase.audit, "r5ast_spc5B", "r5ast_spc5phase"),
        "grow": (grow.audit, "r5ast_spc5B", "r5ast_spc5grow"),
    }
    errors = []
    for key in keys:
        fn, *args = items[key]
        print("begin", key)
        tic = time.process_time()
        try:
            fn(*args)
        except Exception:
            traceback.print_exc()
            errors.append(key)
        print("end", key, time.process_time() - tic)
    if errors:
        raise RuntimeError(errors)


if __name__ == "__main__":
    run(sys.argv[1:])
