"""Vetted relation tables, one module per round. Each defines RELATIONS; a round may also define
REVIEW_DROPS (subjects removed after the run, left out by show_vet)."""

import importlib

ROUNDS = ("round1", "round2", "round3", "round3b", "round4")


def load_round(name: str):
    """The table module for a round name in ROUNDS."""
    if name not in ROUNDS:
        raise ValueError(f"unknown round {name!r}; choose from {ROUNDS}")
    return importlib.import_module(f"{__name__}.{name}")
