# Portions of this file are derived from software licensed under
# the Apache License 2.0 and remain under this license. They have been
# modified and extended for the purposes of this project.
# The original source code is available at
# https://github.com/IBM/FactReasoner/blob/f54259d401899b18c0b4bc1c5ff34d3d28677aee/src/fact_reasoner/argumentation_framework.py

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from math import prod
from typing import Literal, Protocol, overload

from pydantic import BaseModel, Field


class AggregationFunction(Protocol):
    """
    Protocol for a modular argumentation semantics aggregation
    function. See https://doi.org/10.24963/kr.2024/56 for an
    introduction to modular argumentation semantics.
    """

    def __call__(
        self, attacker_strengths: list[float], supporter_strengths: list[float]
    ) -> float: ...


class InfluenceFunction(Protocol):
    """
    Protocol for a modular argumentation semantics influence
    function. See https://doi.org/10.24963/kr.2024/56 for an
    introduction to modular argumentation semantics.
    """

    def __call__(
        self, base_strength: float, aggregate: float, conservativeness: float = 1.0
    ) -> float: ...


@dataclass(frozen=True)
class ArgumentationSemantics:
    """
    A data class for defining argumentation semantics.

    Attributes:
        aggregation_fun: AggregationFunction
            The argumentation semantics aggregation function.
        influence_fun: InfluenceFunction
            The argumentation semantics influence function.
    """

    aggregation_fun: AggregationFunction
    influence_fun: InfluenceFunction


def sum_aggregation(
    attacker_strengths: list[float], supporter_strengths: list[float]
) -> float:
    """
    The sum aggregation function. Used in the Quadratic Energy
    semantics.

    Args:
        attacker_strengths: list[float]
            A list of attacker strengths.
        supporter_strengths: list[float]
            A list of supporter strengths.

    Returns:
        float:
            The resulting aggregate of attacker and supporter
            strengths.
    """
    return sum(supporter_strengths) - sum(attacker_strengths)


def product_aggregation(
    attacker_strengths: list[float], supporter_strengths: list[float]
) -> float:
    """
    The product aggregation function. Used in the DF-QuAD semantics.

    Args:
        attacker_strengths: list[float]
            A list of attacker strengths.
        supporter_strengths: list[float]
            A list of supporter strengths.

    Returns:
        float:
            The resulting aggregate of attacker and supporter
            strengths.
    """
    return prod([1 - a for a in attacker_strengths]) - prod(
        [1 - s for s in supporter_strengths]
    )


def linear_influence(
    base_strength: float, aggregate: float, conservativeness: float = 1.0
) -> float:
    """
    Linear influence function. Used in the DF-QuAD semantics.

    Args:
        base_strength: float
            The base strength of an argument.
        aggregate: float
            The aggregate strength of supporting/attacking arguments,
            computed using the aggregation function.
        conservativeness: float
            The conservativeness parameter. Higher conservativeness
            results in smaller argument strength updates.

    Returns:
        float:
            The updated argument strength.
    """
    return (
        base_strength
        + base_strength * min(0, aggregate) / conservativeness
        + (1 - base_strength) * max(0, aggregate) / conservativeness
    )


def qe_influence(
    base_strength: float, aggregate: float, conservativeness: float = 1.0
) -> float:
    """
    Quadratic Energy influence function. Used in the Quadratic Energy
    semantics.

    Args:
        base_strength: float
            The base strength of an argument.
        aggregate: float
            The aggregate strength of supporting/attacking arguments,
            computed using the aggregation function.
        conservativeness: float
            The conservativeness parameter. Higher conservativeness
            results in smaller argument strength updates.

    Returns:
        float:
            The updated argument strength.
    """
    aggregate /= conservativeness

    def h(agg):
        return max(0, agg) ** 2 / (1 + max(0, agg) ** 2)

    return (
        base_strength
        - base_strength * h(-aggregate)
        + (1 - base_strength) * h(aggregate)
    )


type ArgumentationSemanticsName = Literal["qe", "dfquad"]

SUPPORTED_SEMANTICS: dict[ArgumentationSemanticsName, ArgumentationSemantics] = {
    "qe": ArgumentationSemantics(
        aggregation_fun=sum_aggregation, influence_fun=qe_influence
    ),
    "dfquad": ArgumentationSemantics(
        aggregation_fun=product_aggregation, influence_fun=linear_influence
    ),
}


class ArgumentSource(BaseModel):
    """
    A Pydantic model representing the source of an argument.

    Attributes:
        source_id: str
            The unique identifier of the source.
        chunk_id: int
            The identifier of the document chunk from which the argument was extracted.
        text_spans: list[str]
            A list of text spans that support the argument.
    """

    source_id: str
    chunk_id: int
    text_spans: list[str]


class Argument(BaseModel):
    """
    A Pydantic model representing an argument in the argumentation framework.

    Attributes:
        id: str
            The unique identifier of the argument.
        text: str
            The text of the argument.
        base_score: float
            The base score of the argument, representing its initial strength
            before considering attackers and supporters.
        sources: list[ArgumentSource]
            Optional information about the sources of the argument, such as the
            document chunks it was extracted from and the specific text spans
            that support the argument.
    """

    id: str
    text: str
    base_score: float
    sources: list[ArgumentSource] = Field(default_factory=list)

    @property
    def source_chunk_map(self) -> dict[str, list[int]]:
        """
        Creates a mapping from source IDs to the list of chunk IDs from which
        the argument was extracted.

        Returns:
            dict[str, list[int]]:
                A dictionary mapping source IDs to lists of chunk IDs.
        """
        source_map: dict[str, list[int]] = defaultdict(list)
        for source in self.sources:
            source_map[source.source_id].append(source.chunk_id)
        return source_map


type RelationType = Literal["attack", "support"]


class Relation(BaseModel):
    """
    A Pydantic model representing a relation between arguments in the
    argumentation framework.

    Attributes:
        source_id: str
            The ID of the source argument (the attacker or supporter).
        target_id: str
            The ID of the target argument (the one being attacked or supported).
        type: Literal["attack", "support"]
            The type of the relation, indicating whether it's an attack or
            support relation.
    """

    source_id: str
    target_id: str
    type: RelationType


class ArgumentationFramework(BaseModel):
    """
    A quantitative bipolar argumentation framework (QBAF).

    Attributes:
        arguments: dict[str, Argument]
            A dictionary mapping argument IDs to Argument objects.
        relations: list[Relation]
            A list of Relation objects representing the attack and support
            relations between arguments in the framework.
    """

    arguments: dict[str, Argument] = Field(default_factory=dict)
    relations: list[Relation] = Field(default_factory=list)

    @property
    def root(self) -> Argument:
        """
        Retrieves the root argument of the argumentation framework.

        Retruns:
            Argument:
                The root argument.
        """
        return self.get_topological_sort()[-1]

    def add_argument(self, argument: Argument):
        """
        Adds an argument to the argumentation framework.

        Args:
            argument: Argument
                The Argument object to add to the framework.
        """
        self.arguments[argument.id] = argument

    def add_relation(
        self,
        relation: Relation,
        source: Argument | None = None,
        target: Argument | None = None,
    ):
        """
        Adds a relation to the argumentation framework.

        Args:
            relation: Relation
                The Relation object to add to the framework.
            source: Argument | None
                The source argument of the relation. If provided, it will be
                added to the framework.
            target: Argument | None
                The target argument of the relation. If provided, it will be
                added to the framework.
        """
        if (source is None and relation.source_id not in self.arguments) or (
            target is None and relation.target_id not in self.arguments
        ):
            raise ValueError(
                "Source/target arguments must be provided if not already in the framework."
            )

        if source is not None:
            self.add_argument(source)
        if target is not None:
            self.add_argument(target)

        self.relations.append(relation)

    def get_relations_from(self, node_id: str) -> list[Relation]:
        """
        Retrieves all outgoing edges from the given node.

        Args:
            node_id: str
                The ID of the node for which to retrieve outgoing edges.

        Returns:
            list[Relation]:
                A list of Relation objects representing the outgoing edges from
                the given node.
        """
        return [rel for rel in self.relations if rel.source_id == node_id]

    def get_relations_to(self, node_id: str) -> list[Relation]:
        """
        Retrieves all incoming edges to the given node.

        Args:
            node_id: str
                The ID of the node for which to retrieve incoming edges.

        Returns:
            list[Relation]:
                A list of Relation objects representing the incoming edges to
                the given node.
        """
        return [rel for rel in self.relations if rel.target_id == node_id]

    def get_children(
        self, node_id: str, rel_type: RelationType | None = None
    ) -> list[Argument]:
        """
        Retrieves all children of the given node (i.e., nodes that have
        incoming edges from the given node).

        Args:
            node_id: str
                The ID of the node for which to retrieve children.
            rel_type: RelationType | None
                The type of relations to consider when retrieving children
                (either "attack", "support", or None to consider all
                relations).

        Returns:
            list[Argument]:
                A list of Argument objects representing the children of the
                given node.
        """
        if rel_type is not None:
            return [
                self.arguments[rel.target_id]
                for rel in self.get_relations_from(node_id)
                if rel.type == rel_type
            ]
        else:
            return [
                self.arguments[rel.target_id]
                for rel in self.get_relations_from(node_id)
            ]

    def get_parents(
        self, node_id: str, rel_type: RelationType | None = None
    ) -> list[Argument]:
        """
        Retrieves all parents of the given node (i.e., nodes that have
        outgoing edges to the given node).

        Args:
            node_id: str
                The ID of the node for which to retrieve parents.
            rel_type: RelationType | None
                The type of relations to consider when retrieving parents
                (either "attack", "support", or None to consider all
                relations).

        Returns:
            list[Argument]:
                A list of Argument objects representing the parents of the
                given node.
        """
        if rel_type is not None:
            return [
                self.arguments[rel.source_id]
                for rel in self.get_relations_to(node_id)
                if rel.type == rel_type
            ]
        else:
            return [
                self.arguments[rel.source_id] for rel in self.get_relations_to(node_id)
            ]

    @overload
    def get_attackers(
        self, node_id: str, return_edges: Literal[False] = False
    ) -> list[Argument]: ...
    @overload
    def get_attackers(
        self, node_id: str, return_edges: Literal[True]
    ) -> list[tuple[Relation, Argument]]: ...
    def get_attackers(
        self, node_id: str, return_edges: bool = False
    ) -> list[Argument] | list[tuple[Relation, Argument]]:
        """
        Retrieves attackers of the given node, optionally with the
        corresponding edges.

        Args:
            node_id: str
                The ID of the node for which to retrieve attackers.
            return_edges: bool
                A boolean flag indicating whether to return the
                edges to the attackers.

        Returns:
            list[Argument] | list[tuple[Relation, Argument]]:
                A list of attacker nodes, or, when `return_edges` is True,
                a list of edge and attacker node tuples.
        """
        attacker_edges = [
            e for e in self.get_relations_to(node_id) if e.type == "attack"
        ]
        if return_edges:
            return [(e, self.arguments[e.source_id]) for e in attacker_edges]
        else:
            return [self.arguments[e.source_id] for e in attacker_edges]

    @overload
    def get_supporters(
        self, node_id: str, return_edges: Literal[False] = False
    ) -> list[Argument]: ...
    @overload
    def get_supporters(
        self, node_id: str, return_edges: Literal[True]
    ) -> list[tuple[Relation, Argument]]: ...
    def get_supporters(
        self, node_id: str, return_edges: bool = False
    ) -> list[Argument] | list[tuple[Relation, Argument]]:
        """
        Retrieves supporters of the given node, optionally with the
        corresponding edges.

        Args:
            node_id: str
                The ID of the node for which to retrieve supporters.
            return_edges: bool
                A boolean flag indicating whether to return the
                edges to the supporters.

        Returns:
            list[Argument] | list[tuple[Relation, Argument]]:
                A list of supporter nodes, or, when `return_edges` is True,
                a list of edge and supporter node tuples.
        """
        supporter_edges = [
            e for e in self.get_relations_to(node_id) if e.type == "support"
        ]
        if return_edges:
            return [(e, self.arguments[e.source_id]) for e in supporter_edges]
        else:
            return [self.arguments[e.source_id] for e in supporter_edges]

    def get_topological_sort(self) -> list[Argument]:
        """
        Determines a topological sort of the nodes in the argumentation
        framework.

        Returns:
            list[Argument]:
                A list of arguments in topological order.
        """
        entered_node_ids = []
        visited_node_ids = []

        def visit_node(arg_id: str):
            if arg_id in visited_node_ids:
                # Node already processed
                return
            if arg_id in entered_node_ids:
                raise ValueError(
                    "Unable to determine topological sort — the graph has a cycle."
                )

            entered_node_ids.append(arg_id)

            for child in self.get_children(arg_id):
                visit_node(child.id)

            visited_node_ids.append(arg_id)

        for arg in self.arguments.values():
            visit_node(arg.id)

        return [self.arguments[nid] for nid in visited_node_ids[::-1]]

    def evaluate_strengths(
        self,
        semantics: ArgumentationSemanticsName = "qe",
        conservativeness: float = 1.0,
    ) -> dict[str, float]:
        """
        Evaluates final strengths of the arguments in the argumentation
        framework using the specified semantics. For simplicity, this
        method currently doesn't support AFs with cycles.

        Args:
            semantics: ArgumentationSemanticsName
                The semantics to use for evaluating argument strengths.
            conservativeness: float
                The conservativeness value to use when evaluating argument strengths.

        Returns:
            dict[str, float]:
                A dictionary mapping argument IDs to their final strengths.
        """
        if semantics not in SUPPORTED_SEMANTICS:
            raise ValueError(
                f"Unsupported semantics {semantics}. "
                f"Supported values: {','.join(SUPPORTED_SEMANTICS.keys())}"
            )
        semantics_obj = SUPPORTED_SEMANTICS[semantics]

        strengths: dict[str, float] = {}

        for node in self.get_topological_sort():
            attackers = self.get_attackers(node.id)
            supporters = self.get_supporters(node.id)

            aggregate = semantics_obj.aggregation_fun(
                attacker_strengths=[strengths[a.id] for a in attackers],
                supporter_strengths=[strengths[s.id] for s in supporters],
            )
            strength = semantics_obj.influence_fun(
                base_strength=node.base_score,
                aggregate=aggregate,
                conservativeness=conservativeness,
            )

            strengths[node.id] = strength

        return strengths

    def get_argument_depths(self) -> dict[str, int]:
        """Calculate the depth of each argument in the framework (root = depth 0).

        Returns:
            Dictionary mapping argument IDs to their depths (root = 0, direct
            arguments = 1, etc.)
        """
        depths: dict[str, int] = {self.root.id: 0}
        queue: list[tuple[str, int]] = [(self.root.id, 0)]

        while queue:
            arg_id, depth = queue.pop(0)
            parents = self.get_parents(arg_id)
            for parent in parents:
                if parent.id not in depths:
                    depths[parent.id] = depth + 1
                    queue.append((parent.id, depth + 1))

        return depths

    def prune_by_depth(self, max_depth: int) -> "ArgumentationFramework":
        """Prune the argumentation framework to only include arguments up to a certain depth.

        Note: This method assumes that the argumentation framework is acyclic.

        Args:
            max_depth: The maximum depth of arguments to keep (root = depth 0).

        Returns:
            A new ArgumentationFramework instance containing only arguments up to the specified depth.
        """
        new_af = deepcopy(self)

        depths = new_af.get_argument_depths()
        # Remove arguments beyond max_depth
        args_to_remove = [
            arg_id for arg_id, depth in depths.items() if depth > max_depth
        ]
        for arg_id in args_to_remove:
            del new_af.arguments[arg_id]

        # Remove relations involving removed arguments
        new_af.relations = [
            rel
            for rel in new_af.relations
            if rel.source_id in new_af.arguments and rel.target_id in new_af.arguments
        ]

        return new_af

    def reset_root_base_score(self, new_score: float = 0.5) -> "ArgumentationFramework":
        """Reset the base score of the root argument to a fixed value.

        Args:
            new_score: The new base score to set for the root argument (default: 0.5).

        Returns:
            A new ArgumentationFramework instance with the updated root base score.
        """
        new_af = deepcopy(self)
        root_id = new_af.root.id
        new_af.arguments[root_id].base_score = new_score
        return new_af
