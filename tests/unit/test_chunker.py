import pytest

from src.retrieval.chunker import chunk_policy_markdown, load_and_chunk_policy


def test_real_policy_manual_chunks_cover_all_18_sections_cleanly() -> None:
    chunks = load_and_chunk_policy()

    assert len(chunks) >= 18
    chunk_ids = [c.chunk_id for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids)), "Duplicate chunk_id detected"

    section_ids = {c.section_id for c in chunks}
    assert len(section_ids) == 18
    for expected in ("§1.1", "§2.1", "§2.2", "§3.4", "§4.1", "§5.2", "§6.2"):
        assert expected in section_ids

    for chunk in chunks:
        # Must stay well below BAAI/bge-small-en-v1.5 512-token ceiling
        assert 40 <= chunk.token_count <= 420
        assert chunk.content.startswith(f"[{chunk.section_id} — {chunk.section_title}]")
        assert "**Category:**" not in chunk.content
        assert "## Chapter" not in chunk.content


def test_long_section_splits_with_overlap_and_preserves_metadata() -> None:
    para_a = " ".join(["alpha"] * 70) + " unique_boundary_phrase."
    para_b = " ".join(["beta"] * 70) + " second_section_rule."
    para_c = " ".join(["gamma"] * 70) + " final_clause_text."

    sample_md = (
        "### §9.1 Long Sample Policy\n"
        "**Category:** test_category\n\n"
        f"{para_a}\n\n"
        f"{para_b}\n\n"
        f"{para_c}\n"
    )

    chunks = chunk_policy_markdown(sample_md, max_tokens=160, overlap_tokens=30)

    assert len(chunks) >= 2
    assert [c.chunk_id for c in chunks] == [f"POLICY-9.1-{i}" for i in range(len(chunks))]
    for chunk in chunks:
        assert chunk.section_id == "§9.1"
        assert chunk.section_title == "Long Sample Policy"
        assert chunk.category == "test_category"

    # Overlap check: trailing boundary marker from chunk 0 appears in chunk 1
    assert "unique_boundary_phrase." in chunks[0].content
    assert "unique_boundary_phrase." in chunks[1].content


def test_chunker_rejects_missing_sections_or_category() -> None:
    with pytest.raises(ValueError, match="No policy sections"):
        chunk_policy_markdown("# Just a title with no sections")

    with pytest.raises(ValueError, match="Category"):
        chunk_policy_markdown("### §1.1 Missing Category\nSome policy text without category.")
