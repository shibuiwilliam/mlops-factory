"""Test kit of the ports (P03, design 19 §6): in-memory fakes, fault injection and the conformance suites.

Development only (the materials map's `dev`); the product never imports it. An adapter conforms when every
applicable check of its port's suite passes against a harness of it:

    from mlops_factory.testing.kits.ports.conformance import SUITES, run_suite
    assert run_suite(SUITES["ObjectStore"], make_harness, tmp_path) == []
"""
