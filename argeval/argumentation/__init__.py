"""Computational argumentation module."""

from .framework import (
    Argument,
    ArgumentSource,
    Relation,
    RelationType,
    ArgumentationFramework,
    ArgumentationSemantics,
    ArgumentationSemanticsName,
    SUPPORTED_SEMANTICS,
    sum_aggregation,
    product_aggregation,
    linear_influence,
    qe_influence,
)

__all__ = [
    "Argument",
    "ArgumentSource",
    "Relation",
    "RelationType",
    "ArgumentationFramework",
    "ArgumentationSemantics",
    "ArgumentationSemanticsName",
    "SUPPORTED_SEMANTICS",
    "sum_aggregation",
    "product_aggregation",
    "linear_influence",
    "qe_influence",
]
