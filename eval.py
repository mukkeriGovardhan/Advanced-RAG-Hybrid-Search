"""RAGAS evaluation. Usage: python eval.py sql_practise_book.pdf"""
import asyncio
import os
import sys
from functools import lru_cache

from openai import AsyncOpenAI
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

from rag import LLM_MODEL, answer, build_index, load_chunks, retrieve

# (question, reference answer taken from the book)
TESTS = [
    ("What is a composite index?",
     "A composite index is an index on two or more columns of a table."),
    ("What does TRUNCATE TABLE do?",
     "It deletes all data from an existing table but keeps the table structure."),
    ("What is a view?",
     "A view is a SQL statement stored in the database with a name. "
     "It acts as a virtual table."),
    ("How is HAVING different from WHERE?",
     "WHERE sets conditions on selected columns, while HAVING sets conditions "
     "on groups created by GROUP BY."),
    ("What does UNHEX do?",
     "It performs the inverse of HEX, converting pairs of hexadecimal digits "
     "into characters returned as a binary string."),
]


@lru_cache(maxsize=1)
def get_embeddings():
    return HuggingFaceEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")


async def _score(question, response, contexts, reference):
    async with AsyncOpenAI(
        api_key=os.environ["GROQ_API_KEY"],
        base_url="https://api.groq.com/openai/v1",
        max_retries=8,  # waits and retries on free-tier rate limits
    ) as client:
        llm = llm_factory(LLM_MODEL, client=client, max_tokens=4096)
        faithfulness = await Faithfulness(llm=llm).ascore(
            user_input=question, response=response, retrieved_contexts=contexts)
        relevancy = await AnswerRelevancy(
            llm=llm, embeddings=get_embeddings(), strictness=1
        ).ascore(user_input=question, response=response)
        scores = {
            "faithfulness": faithfulness.value,
            "answer_relevancy": relevancy.value,
        }
        if reference:  # these two need a known correct answer
            precision = await ContextPrecision(llm=llm).ascore(
                user_input=question, reference=reference,
                retrieved_contexts=contexts)
            recall = await ContextRecall(llm=llm).ascore(
                user_input=question, reference=reference,
                retrieved_contexts=contexts)
            scores["context_precision"] = precision.value
            scores["context_recall"] = recall.value
    return scores


def score_answer(question, response, hits, reference=None):
    contexts = [h["text"] for h in hits]
    return asyncio.run(_score(question, response, contexts, reference))


def run_tests(index, chunks, mode="rerank"):
    """Score every test question. Returns (rows, averages)."""
    rows = []
    for question, reference in TESTS:
        hits = retrieve(question, index, chunks, mode=mode)
        response = answer(question, hits)
        scores = score_answer(question, response, hits, reference)
        rows.append({"question": question, **scores})
    averages = {
        name: sum(row[name] for row in rows) / len(rows)
        for name in rows[0] if name != "question"
    }
    return rows, averages


if __name__ == "__main__":
    chunks = load_chunks(sys.argv[1])
    rows, averages = run_tests(build_index(chunks), chunks)
    for row in rows:
        print(row)
    print("\nAverage scores")
    for name, value in averages.items():
        print(f"{name:18} {value:.2f}")