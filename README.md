# Semi-Structured-Overlap-Penalization
GitHub for CS646 final project. Can penalizing overlapping information of semi-structured document fields during re-ranking improve retrieval performance?

NOTE: May need to switch between numpy versions while running files, as different libraries (geomstats, scipy) require different numpy versions to run.

Link to datasets: https://huggingface.co/datasets/dallan-umass/stark/tree/main 

To replicate project: either download original STaRK datasets (then run STaRK processing scripts), or download processed STaRK jsons from huggingface dataset. The query files can also be found on either the STaRK website or the huggingface dataset. Next, either re-index and re-run BM25 over the datasets with the initial BM25 run files, or download bm25_runs.json from the huggingface dataset. To run OPRR, the processed BM25 runs can be generated with get_json_for_reranking.py. Alternatively, most of the processed jsons are on huggingface, though the synthesized amazon query file couldn't be uploaded due to technical issues. Finally, OPRR can be run for re-ranking and evaluated using the final two evaluation scripts.

Description of files:

For processing STaRK datasets into workable format for our model and computational limits:

  - get_stark_as_text.py: convert STaRK-prime and STaRK-mag datasets to jsons, where each line is a {doc_field : contents} dict
  - get_amazon_as_json.py: same process for STaRK-amazon. Data size required slight tweaks to the code.
  - check_stark_text.py: Print from the STaRK jsons, used to check if previous scripts worked as intended

The jsons created by the above scripts can all be found on the huggingface at the top of this README.

For initial BM25 run:

  - create_bm25_index.py: index the entire corpus with bm25 (sorted by category)
  - run_bm25.py: run bm25 on the entire corpus (sorted by category)
  - eval_runs_bm25.py: Get evaluation metrics for bm25 over the corpus

For reranking:

  - get_json_for_reranking.py: Creates jsons for each (category, generated-by)--these jsons are on the huggingface dataset
  - rerank_with_overlap_pen.py: Rerank results from bm25_runs.json (on huggingface)
  - eval_runs_op.py: Get evaluation metrics for OPRR over the corpus

Miscellaneous:

  - get_qrels.py: Get query relevance judgements for the STaRK benchmark

## Baselines
For setup and instructions on running the STaRK-Prime and STaRK-MAG retrieval baselines, mFAR, and RRF experiments, see [baselines/README.md](baselines/README.md).
