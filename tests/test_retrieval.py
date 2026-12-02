"""Retrieval: BM25 basics, RRF, and who is allowed to vote."""

from diagnostic_assist.retrieval import Bm25Index, HybridRetriever, rrf_fuse


def test_bm25_prefers_the_document_with_the_rare_term():
    index = Bm25Index({"a": ["water", "leak", "pump"], "b": ["water", "drip"], "c": ["noise", "knock"]})
    ranked = [doc for doc, _ in index.search(["pump", "water"])]
    assert ranked[0] == "a"
    assert "c" not in ranked


def test_rrf_rewards_agreement_between_channels():
    fused = [doc for doc, _ in rrf_fuse([["x", "y", "z"], ["y", "x", "w"]])]
    assert set(fused[:2]) == {"x", "y"}
    assert fused[-1] in {"z", "w"}


def test_search_stays_inside_the_equipment_family(cases, encoder):
    retriever = HybridRetriever(cases, encoder)
    found = retriever.search("Water leaking from the machine.", "Water Chiller CH", exclude={"C-49590"})
    families = {retriever.cases[n.case_id].equipment_family for n in found}
    assert families == {"Water Chiller CH"}


def test_cross_language_match_comes_from_the_dense_channel(cases, encoder):
    others = [c for c in cases if c.case_id != "C-48377"]
    with_dense = HybridRetriever(others, encoder).search(
        "Maschine startet nicht, keine Anzeige am Display.", "Air Compressor CX"
    )
    assert "C-48211" in [n.case_id for n in with_dense[:3]]  # English "won't start, no lights on the panel"


def test_a_shared_generic_word_alone_does_not_make_a_neighbour(cases, encoder):
    """With a dense channel, "display" alone must not pull in the valve cases."""
    others = [c for c in cases if c.case_id != "C-48377"]
    found = HybridRetriever(others, encoder).search(
        "Maschine startet nicht, keine Anzeige am Display.", "Air Compressor CX"
    )
    assert "C-49266" not in [n.case_id for n in found]  # Italian overheating case that also says "display"


def test_weights_decay_with_rank(cases, encoder):
    found = HybridRetriever(cases, encoder).search("Unit won't start, panel dead", "Air Compressor CX")
    weights = [n.weight for n in found]
    assert weights == sorted(weights, reverse=True)
    assert weights[0] == 1.0
