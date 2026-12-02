#: Bound on a child process doing one small job -- a CLI invocation, an import
#: check, a short fit. Generous: what it catches is a child that never returns,
#: which would otherwise ride the CI job's own timeout with nothing to say why.
SUBPROCESS_TIMEOUT_S = 600

#: Bound on a child running the whole pipeline on a test simulation.
PIPELINE_TIMEOUT_S = 1200
