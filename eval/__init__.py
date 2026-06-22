"""Eval harness for the EDGAR RAG system.

Two pieces, per final_design.md §5.1:
  - gen_questions.py   synthetic gold set (4 question types), working backwards
                       from indexed chunks -> eval/data/gold_set.jsonl
  - retrieval_eval.py  recall@10 / nDCG@10 / MRR over the gold set, sweeping the
                       config.retrieval knobs; one CSV iteration per run.

The harness scores whatever retriever `eval.retriever.load_retriever` resolves
to — by default the real app.backend.rag.Retriever.
"""
