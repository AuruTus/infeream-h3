"""Legal serial phase orders for the H3 image request DAGs."""

TEXT_PHASES = ("encode", "sample", "decode")
EDIT_PHASES = ("condition", "reference_encode", "sample", "decode")

# Both producers consume the reference independently. The single-device runner
# completes each before starting the joint sampler.
EDIT_PHASE_ORDERS = (EDIT_PHASES, (EDIT_PHASES[1], EDIT_PHASES[0], *EDIT_PHASES[2:]))
