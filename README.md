# GeoE: A Geoscience Domain Intelligent Agent Testing Benchmark

This project is a testing benchmark for intelligent agents in the geoscience domain. It evaluates the performance of Retrieval-Augmented Generation (RAG) and Large Language Models (LLMs) in handling geoscience-related queries.

## Project Structure

- `main.py`: The main script to perform RAG and LLM calls.
- `eval.py`: The evaluation script that uses an LLM judge to assess performance.
- `data/GeoQ&A.json`: The Q&A dataset containing geoscience questions and answers.
- `data/pdf_info.json`: The foundational database with PDF information, [click here for download](https://pan.quark.cn/s/385312639d6b?pwd=SQER)
- `prompt/`: Directory containing prompt files for evaluation and other purposes.
  - `eval260316.txt`
  - `p1.txt`
  - `p2.txt`
  - `p3.txt`

## Usage

1. Run `python main.py` to execute RAG and LLM calls.
2. Run `python eval.py` to evaluate the results using an LLM judge.

## Environment Setup

1. Create and activate a Python virtual environment:
   - macOS / Linux:
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```
   - Windows:
     ```powershell
     python -m venv venv
     .\venv\Scripts\Activate.ps1
     ```
2. Install required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Configure the OpenAI-compatible API settings in `main.py` or `utils.py`:
   - Set `api_key` in `main.py` or `openai_api_key` in `eval.py`.
   - Update `url` or `openai_api_base` to point to your model server.
4. Ensure the prompt files and data files exist before running the scripts:
   - `prompt/p1.txt`, `prompt/p2.txt`, `prompt/p3.txt`
   - `data/GeoQ&A.json`
   - `data/pdf_info.json`

> Tip: Use `python -m pip install --upgrade pip` before installing dependencies if you see package installation issues.

## License

This project is licensed under the MIT License. See `MIT License.txt` for details.
