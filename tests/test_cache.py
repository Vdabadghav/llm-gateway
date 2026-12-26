"""Cache correctness. A wrong hit is worse than a miss, so most of these tests
are about what must NOT be served from cache."""
from __future__ import annotations

import pytest

from gateway.cache.embedder import HashingEmbedder
from gateway.cache.layer import ResponseCache
from gateway.cache.stores import MemoryKVStore, MemoryVectorStore
from gateway.schemas import ChatChoice, ChatRequest, ChatResponse, Message, Usage


def make_cache(**kwargs) -> ResponseCache:
    defaults = dict(
        exact_ttl_s=60,
        semantic_enabled=True,
        semantic_ttl_s=60,
        semantic_threshold=0.93,
        semantic_max_candidates=64,
        semantic_max_temperature=0.3,
    )
    defaults.update(kwargs)
    return ResponseCache(
        kv=MemoryKVStore(),
        vectors=MemoryVectorStore(),
        embedder=HashingEmbedder(dim=384),
        **defaults,
    )


def response_for(text: str) -> ChatResponse:
    return ChatResponse(
        id="chatcmpl-test",
        created=0,
        model="gw-large",
        choices=[ChatChoice(message=Message(role="assistant", content=text))],
        usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


def req(prompt: str, **kwargs) -> ChatRequest:
    return ChatRequest(model="chat-default", messages=[Message(role="user", content=prompt)], **kwargs)


async def test_exact_hit_round_trips():
    cache = make_cache()
    r = req("What is the capital of France?")
    assert (await cache.lookup("acme", r)).tier == "none"

    await cache.store("acme", r, response_for("Paris."))
    hit = await cache.lookup("acme", r)
    assert hit.tier == "exact"
    assert hit.response.choices[0].message.content == "Paris."


async def test_tenants_do_not_share_cache_entries():
    """Cross-tenant leakage would be a data incident, not a bug."""
    cache = make_cache()
    r = req("internal roadmap for Q3")
    await cache.store("acme", r, response_for("secret"))
    assert (await cache.lookup("globex", r)).tier == "none"


async def test_semantic_hit_on_casing_and_punctuation():
    cache = make_cache()
    await cache.store("acme", req("What is the capital of France?"), response_for("Paris."))
    hit = await cache.lookup("acme", req("what is the capital of france"))
    assert hit.tier == "semantic" and hit.similarity >= 0.93


async def test_unrelated_prompts_do_not_match():
    cache = make_cache()
    await cache.store("acme", req("What is the capital of France?"), response_for("Paris."))
    for other in (
        "Explain gradient descent in two sentences",
        "Write a SQL query that joins orders and customers",
        "What is the capital of Japan?",
    ):
        got = await cache.lookup("acme", req(other))
        assert got.tier == "none", f"{other!r} must not match (sim {got.similarity:.3f})"


async def test_high_temperature_bypasses_semantic_cache():
    """A caller asking for variety must not receive a neighbour's answer."""
    cache = make_cache()
    await cache.store("acme", req("write me a tagline", temperature=0.0), response_for("A"))
    hot = await cache.lookup("acme", req("write me a tagline", temperature=1.2))
    assert hot.tier == "none"


async def test_cache_false_opts_out_entirely():
    cache = make_cache()
    r = req("ping", cache=False)
    await cache.store("acme", r, response_for("pong"))
    assert (await cache.lookup("acme", r)).tier == "none"
    assert cache.stats["stores"] == 0


async def test_different_system_prompt_is_a_different_namespace():
    """Same question, different instructions, different correct answer."""
    cache = make_cache()
    with_system = ChatRequest(
        model="chat-default",
        messages=[
            Message(role="system", content="Answer only in French."),
            Message(role="user", content="What is the capital of France?"),
        ],
    )
    await cache.store("acme", req("What is the capital of France?"), response_for("Paris."))
    assert (await cache.lookup("acme", with_system)).tier == "none"


async def test_default_threshold_rejects_dangerous_near_misses():
    """The measured failure mode of lexical embeddings, pinned as a test.

    A hashing embedder scores by token overlap, so "capital of Japan" (0.80)
    and a negated question (0.88) both score *higher* against "capital of
    France" than a true paraphrase like "tell me the capital of France" (0.66).
    The 0.93 default threshold is what keeps those two out; see
    bench/calibrate_semantic_cache.py for the full sweep.
    """
    cache = make_cache()
    await cache.store("acme", req("What is the capital of France?"), response_for("Paris."))
    for dangerous in ("What is the capital of Japan?", "What is not the capital of France?"):
        got = await cache.lookup("acme", req(dangerous))
        assert got.tier == "none", f"{dangerous!r} hit at sim {got.similarity:.3f}"


async def test_lowering_the_threshold_admits_a_false_hit():
    """Direct evidence for the threshold's job: at 0.75 the Japan question is
    served France's answer. This is the regression guard against anyone
    'improving' the hit rate by dropping the threshold."""
    loose = make_cache(semantic_threshold=0.75)
    await loose.store("acme", req("What is the capital of France?"), response_for("Paris."))
    got = await loose.lookup("acme", req("What is the capital of Japan?"))
    assert got.tier == "semantic" and got.response.choices[0].message.content == "Paris."


async def test_hit_rate_accounting():
    cache = make_cache()
    r = req("hello")
    await cache.lookup("acme", r)          # miss
    await cache.store("acme", r, response_for("hi"))
    await cache.lookup("acme", r)          # exact hit
    assert cache.stats["misses"] == 1
    assert cache.stats["exact_hits"] == 1
    assert cache.hit_rate() == pytest.approx(0.5)


async def test_candidate_set_is_bounded():
    """Memory per namespace must not grow with traffic."""
    cache = make_cache(semantic_max_candidates=8)
    for i in range(50):
        await cache.store("acme", req(f"unique question number {i}"), response_for(str(i)))
    size = await cache._vectors.size(ResponseCache.namespace("acme", req("x")))
    assert size <= 8


async def test_embedder_is_deterministic_across_processes():
    """Cache keys and vectors must survive a restart, so no PYTHONHASHSEED."""
    a = HashingEmbedder(dim=384).encode("stable text")
    b = HashingEmbedder(dim=384).encode("stable text")
    assert (a == b).all()
    assert abs(float((a * a).sum()) - 1.0) < 1e-5, "vectors must be L2-normalised"


async def test_discriminator_guard_blocks_per_entity_false_hits():
    """The highest-value guard in the cache, and the one the benchmark found.

    Two prompts differing only in a ticket number are ~0.99 similar to an
    embedding model and have completely different correct answers.
    """
    cache = make_cache(semantic_threshold=0.80)
    await cache.store(
        "acme", req("Summarise ticket 4181 and list the next action"), response_for("Ticket 4181: refund issued.")
    )
    got = await cache.lookup("acme", req("Summarise ticket 4182 and list the next action"))
    assert got.tier == "none", "a different ticket must never be served a neighbour's answer"
    # The two prompts are ~0.90 similar, so similarity alone would have served
    # the wrong answer; they are separated structurally instead.
    assert ResponseCache.namespace("acme", req("Summarise ticket 4181 x")) != ResponseCache.namespace(
        "acme", req("Summarise ticket 4182 x")
    )


async def test_guard_allows_matching_identifiers():
    """The guard must not block a genuine paraphrase about the same entity."""
    cache = make_cache(semantic_threshold=0.80)
    await cache.store("acme", req("Summarise ticket 4181 and list the next action"), response_for("ok"))
    got = await cache.lookup("acme", req("summarise ticket 4181 and list the next action"))
    assert got.tier == "semantic"


async def test_guard_covers_emails_and_amounts():
    cache = make_cache(semantic_threshold=0.70)
    await cache.store("acme", req("Draft a refund note to alice@acme.com"), response_for("A"))
    other = await cache.lookup("acme", req("Draft a refund note to bob@acme.com"))
    assert other.tier == "none"


async def test_guard_is_inert_for_prompts_without_identifiers():
    cache = make_cache()
    await cache.store("acme", req("What is the capital of France?"), response_for("Paris."))
    assert (await cache.lookup("acme", req("what is the capital of france"))).tier == "semantic"


async def test_empty_partition_skips_the_embedding():
    """Performance regression guard, from the microbenchmark finding.

    Embedding dominates the cost of a semantic miss (0.27 ms of 0.45 ms), so a
    prompt that lands in an empty partition must be answered 'miss' without
    paying for one.
    """
    cache = make_cache()
    before = cache.stats["embeddings_computed"]
    got = await cache.lookup("acme", req("Summarise case 99812 for the account team"))
    assert got.tier == "none"
    assert cache.stats["embeddings_computed"] == before, "no embedding for an empty partition"
    assert cache.stats["semantic_skipped_empty_partition"] == 1


async def test_populated_partition_still_embeds():
    cache = make_cache()
    await cache.store("acme", req("What is the capital of France?"), response_for("Paris."))
    before = cache.stats["embeddings_computed"]
    assert (await cache.lookup("acme", req("what is the capital of france"))).tier == "semantic"
    assert cache.stats["embeddings_computed"] == before + 1
