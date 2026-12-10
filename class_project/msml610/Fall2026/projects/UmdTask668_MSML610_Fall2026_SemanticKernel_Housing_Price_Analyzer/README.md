# Semantic Kernel Housing Price Analyzer

MSML610 Fall 2026, University of Maryland, College Park. Project 2 (Medium),
issue #668, group 15.

- Python and scikit-learn analyze the
  [UCI Real Estate Valuation](https://archive.ics.uci.edu/dataset/477/real+estate+valuation+data+set)
  dataset (414 sales, Sindian District, New Taipei City, 2012-2013):
  validation, exploratory and correlation analysis, Linear Regression and
  Random Forest, cross-validation, residuals, and feature explanations
- A Microsoft Semantic Kernel agent answers natural-language requests. The
  language model chooses among six plugin functions, Semantic Kernel runs
  them, and the numbers come from Python. An automatic check compares the
  dataset facts, test metrics, coefficients, and importances in each answer
  with the function results
- Everything runs in the course Docker image

More detail:

- [Technical guide](TECHNICAL_GUIDE.md): architecture, functions, plugin
  contracts, notebooks, tests, verified results, troubleshooting
- [Technical report](REPORT.md): methodology, results, limitations, and
  conclusions

## Quick Start

All commands run from the project directory:

```bash
> cd $GIT_ROOT/class_project/msml610/Fall2026/projects/UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer
```

1. Build the Docker image:

   ```bash
   > ./docker_build.sh
   ```

2. Configure the language model (only needed for live agent answers). Copy
   the template and set a provider; `.env` is ignored by Git, never commit
   keys:

   ```bash
   > cp .env.example .env
   ```

   - Groq (hosted, free plan): `HOUSING_LLM_PROVIDER=groq` and
     `GROQ_API_KEY=<your key from console.groq.com>`
   - Ollama (local, default): run `ollama pull qwen3:4b` and `ollama serve`
     on the host

3. Start a shell in the container and go to the project directory:

   ```bash
   > ./docker_bash.sh
   > cd /git_root/class_project/msml610/Fall2026/projects/UmdTask668_MSML610_Fall2026_SemanticKernel_Housing_Price_Analyzer
   ```

4. Run the tests (no API key needed):

   ```bash
   > python -m pytest test/test_housing_data.py test/test_housing_models.py test/test_housing_eda.py test/test_housing_kernel.py test/test_housing_llm.py test/test_housing_agent.py test/test_housing_verify.py test/test_housing_eval.py
   ```

5. Run the analysis without a language model:

   ```bash
   > python housing_data.py     # downloads the data once and caches it in data/
   > python housing_models.py   # model comparison, coefficients, importances
   ```

6. Ask the agent (needs step 2):

   ```bash
   > python housing_agent.py "Give me a complete housing analysis."
   ```

   The script prints the answer, the execution trace of the functions the
   model called, and the check of the numbers in the answer.

7. Open the notebooks with JupyterLab (from the host, port 8888):

   ```bash
   > ./docker_jupyter.sh
   ```

   - `*.example.ipynb`: the full analysis and the agent on the UCI data
   - `*.API.ipynb`: a tutorial of the Semantic Kernel API
   - Both run offline by default (recorded or scripted model answers); set
     `RUN_LIVE = True` in the example notebook for live answers

## Example Requests

- "Analyze housing prices."
- "Which features have the strongest relationship with housing prices?"
- "Show me the correlation between distance to MRT and house price."
- "Compare Linear Regression and Random Forest."
- "Explain why Random Forest performs better."
- "Explain the most important housing price factors."
- "Give me a complete housing analysis."

## Results at a Glance

| Model             | Test MAE | Test RMSE | Test R² | 5-fold CV R² (train) |
| ----------------- | -------: | --------: | ------: | -------------------: |
| Linear Regression |   5.3054 |    7.3148 |  0.6811 |        0.548 ± 0.111 |
| Random Forest     |   3.9652 |    5.6705 |  0.8083 |        0.657 ± 0.099 |

- Distance to the nearest MRT station has the strongest correlation with
  price (Pearson -0.67) and the highest Random Forest importance. This is
  association, not causation
- Random Forest has the lower test RMSE in 9 of 10 train/test splits

## Team

- Tejarsha Chappidi
- Muazuddin Syed
