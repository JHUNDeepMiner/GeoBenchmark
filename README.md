已整理 Markdown 格式，并在末尾新增 **Citation（论文引用）**，可直接替换原 README：

````markdown
# GeoE: A Geoscience Domain Intelligent Agent Testing Benchmark

GeoE is a benchmark for evaluating intelligent agents in the geoscience domain. It assesses the performance of Retrieval-Augmented Generation (RAG) systems and Large Language Models (LLMs) in answering geoscience-related questions.

## Project Structure

- `main.py`: Main script for running RAG and LLM calls.
- `eval.py`: Evaluation script that uses an LLM judge to assess performance.
- `data/GeoQ&A.json`: Dataset containing geoscience questions and reference answers.
- `data/pdf_info.json`: Foundational database containing PDF information. [Download here](https://pan.quark.cn/s/385312639d6b?pwd=SQER) (access code: `SQER`).
- `prompt/`: Directory containing prompt files:
  - `eval260316.txt`
  - `p1.txt`
  - `p2.txt`
  - `p3.txt`

## Environment Setup

### 1. Create and activate a Python virtual environment

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows PowerShell:**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> Tip: If you encounter package installation issues, try upgrading pip with `python -m pip install --upgrade pip`.

### 3. Configure API settings

Configure the OpenAI-compatible API settings in the relevant scripts (`main.py`, `eval.py`, or `utils.py`):

- Set `api_key` in `main.py` or `openai_api_key` in `eval.py`.
- Update `url` or `openai_api_base` to point to your model server.

### 4. Prepare data and prompt files

Ensure the following files are available before running the scripts:

- `prompt/p1.txt`
- `prompt/p2.txt`
- `prompt/p3.txt`
- `prompt/eval260316.txt`
- `data/GeoQ&A.json`
- `data/pdf_info.json`

## Usage

### Run RAG and LLM calls

```bash
python main.py
```

### Evaluate the results

```bash
python eval.py
```

The evaluation script uses an LLM judge to assess the generated responses.

## Citation

If you use GeoE in your research, please cite the following paper:

Chen, Q., Zhou, D., Duan, D. *et al.* Geological expert: a benchmark for the large language model and its implication for geoscience agent. *Earth Sci Inform* **20**, 7 (2027). https://doi.org/10.1007/s12145-026-02325-1

## License

This project is licensed under the MIT License. See [MIT License.txt](MIT%20License.txt) for details.
````
