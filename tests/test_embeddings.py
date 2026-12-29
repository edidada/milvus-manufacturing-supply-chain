from __future__ import annotations

import math

import pytest

from milvus_mssc.embeddings import HashingTextEmbedder, cosine_similarity, extract_lexical_tokens


def test_embedding_is_deterministic_and_normalized() -> None:
    embedder = HashingTextEmbedder(128)
    text = "深沟球轴承 6205-2RS 内径25mm 双面橡胶密封"
    first = embedder.embed(text)
    second = HashingTextEmbedder(128).embed(text)
    assert first == second
    assert len(first) == 128
    assert math.isclose(math.fsum(value * value for value in first), 1.0, abs_tol=1e-9)


def test_embed_batch_matches_single_embed(embedder: HashingTextEmbedder) -> None:
    texts = ["深沟球轴承 6205-2RS", "无刷直流电机 24V 120W"]
    assert embedder.embed_batch(texts) == [embedder.embed(text) for text in texts]


def test_similar_text_is_closer_than_unrelated_text(embedder: HashingTextEmbedder) -> None:
    query = embedder.embed("深沟球轴承 6205-2RS 双面橡胶密封")
    near = embedder.embed("深沟球轴承 6205-2RS 内径25mm 外径52mm 双面橡胶密封 低噪声")
    far = embedder.embed("无刷直流电机 24V 额定功率120W 额定转速3000rpm")
    assert cosine_similarity(query, near) > 0.6
    assert cosine_similarity(query, near) > cosine_similarity(query, far) + 0.3


def test_embedding_rejects_blank_text(embedder: HashingTextEmbedder) -> None:
    with pytest.raises(ValueError):
        embedder.embed("   ")
    with pytest.raises(ValueError):
        embedder.embed("!!!")


@pytest.mark.parametrize("dimension", [0, 7, -1, 4.0, True, "256"])
def test_embedder_rejects_invalid_dimension(dimension: object) -> None:
    with pytest.raises(ValueError):
        HashingTextEmbedder(dimension)  # type: ignore[arg-type]


def test_cosine_similarity_edges() -> None:
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
    assert cosine_similarity([1.0, 0.0], [2.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        cosine_similarity([1.0], [1.0, 2.0])


def test_extract_lexical_tokens_covers_ascii_and_cjk() -> None:
    tokens = extract_lexical_tokens("轴承 6205-2RS")
    assert "6205" in tokens
    assert "2rs" in tokens
    assert "c2:轴承" in tokens
    assert "c1:轴" in tokens