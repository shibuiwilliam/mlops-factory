"""Adapters: the implementations of the ports (design 19 §2, ADR-0079, P04).

`adapters.local` wraps today's local code; vendor adapters (`adapters.<vendor>`) come later. Only the
composition root (`mlops_factory.composition`) imports an adapter; everything else uses the ports.
"""
