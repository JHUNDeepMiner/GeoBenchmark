# GeoE: A Geoscience Domain Intelligent Agent Testing Benchmark

This project is a testing benchmark for intelligent agents in the geoscience domain. It evaluates the performance of Retrieval-Augmented Generation (RAG) and Large Language Models (LLMs) in handling geoscience-related queries.

## Project Structure

- `main.py`: The main script to perform RAG and LLM calls.
- `eval.py`: The evaluation script that uses an LLM judge to assess performance.
- `data/GeoQ&A.json`: The Q&A dataset containing geoscience questions and answers.
- `data/pdf_info.json`: The foundational database with PDF information.
- `prompt/`: Directory containing prompt files for evaluation and other purposes.
  - `eval260316.txt`
  - `p1.txt`
  - `p2.txt`
  - `p3.txt`

## Usage

1. Run `python main.py` to execute RAG and LLM calls.
2. Run `python eval.py` to evaluate the results using an LLM judge.

## License

This project is licensed under the MIT License. See `MIT License.txt` for details.