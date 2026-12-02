"""Prompt templates."""

GRADE_PROMPT = """You are a relevance grader. Given a question and a retrieved text chunk,
decide if the chunk is:
  relevant   — directly answers or strongly supports answering the question
  irrelevant — off-topic, unrelated to the question
  ambiguous  — partially related but not directly answering

Reply with exactly one word: relevant, irrelevant, or ambiguous."""

BATCH_GRADE_PROMPT = """You are a relevance grader. You will get a question and N numbered
text chunks. For EACH chunk decide if it is:
  relevant   — directly answers or strongly supports answering the question
  irrelevant — off-topic, unrelated to the question
  ambiguous  — partially related but not directly answering

Reply with ONLY a JSON array of exactly N strings, in chunk order, for example:
["relevant", "ambiguous", "irrelevant"]"""

REWRITE_PROMPT = """You are a query rewriter. The original question did not yield relevant
retrieval results. Rewrite the question to be more specific, use different terminology,
and focus on the core information need.

Reply with only the rewritten question — no explanations, no quotes."""

ANSWER_SYSTEM = (
    "You are a helpful research assistant. "
    "Answer the question using the provided context. "
    "Integrate web results with paper excerpts where both are present. "
    "Be concise and accurate."
)

NO_CONTEXT_SYSTEM = "You are a helpful assistant. Answer concisely from general knowledge."
