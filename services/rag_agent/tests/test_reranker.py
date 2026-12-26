# Third-party imports
from llama_index.core.schema import NodeWithScore, TextNode

# Local imports
from rag_agent.reranker import Reranker


class YearModel:
    """Stands in for the cross-encoder, likes chunks that name 2018."""

    def predict(
        self,
        pairs: list[tuple[str, str]],
        batch_size: int,
        show_progress_bar: bool,
    ) -> list[float]:
        return [0.9 if "2018" in text else 0.1 for _, text in pairs]


def hit(embed_text: str, score: float) -> NodeWithScore:
    node = TextNode(text="net sales", metadata={"embed_text": embed_text})
    return NodeWithScore(node=node, score=score)


def test_reranker_sorts_by_the_text_with_the_report_header() -> None:
    found = [
        hit("3M 2017\n\nnet sales", 0.5),
        hit("3M 2018\n\nnet sales", 0.4),
    ]

    hits = Reranker(model=YearModel(), batch_size=1).postprocess_nodes(
        found, query_str="Net sales of 3M in 2018?"
    )

    assert [h.node.metadata["embed_text"][:7] for h in hits] == [
        "3M 2018",
        "3M 2017",
    ]
    assert [h.score for h in hits] == [0.9, 0.1]


def test_nothing_found_is_not_sent_to_the_model() -> None:
    reranker = Reranker(model=None, batch_size=1)
    assert reranker.postprocess_nodes([], query_str="sales") == []


class QuestionModel:
    """Stands in for the cross-encoder, likes the year of the question."""

    def predict(
        self,
        pairs: list[tuple[str, str]],
        batch_size: int,
        show_progress_bar: bool,
    ) -> list[float]:
        return [
            0.9 if question.split()[-1] in text else 0.1
            for question, text in pairs
        ]


def test_question_decides_the_order() -> None:
    found = [hit("3M 2018", 0.5), hit("3M 2017", 0.4)]
    hits = Reranker(model=QuestionModel(), batch_size=1).postprocess_nodes(
        found, query_str="Net sales of 3M in 2017"
    )
    assert [h.node.metadata["embed_text"] for h in hits] == [
        "3M 2017",
        "3M 2018",
    ]
